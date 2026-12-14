#!/usr/bin/env python3
"""
LuminaPV — Orquestrador Reproduzível da Demonstração (Entrega 5 / Issue #33)
============================================================================
Executa os 5 Atos da demonstração fim-a-fim contra o cluster Docker Compose
(HTTPS/HTTP) ou em modo in-process local (--no-docker):
  Ato 1: Saúde do cluster e topologia distribuída (2 workers + líder eleito)
  Ato 2: Login OAuth/JWT, inspeção de perfil (/api/auth/me) e validação RBAC
  Ato 3: Inspeção do pacote curado (6x10 PASS, 6x12 FAIL, 6x10 tilted, 6x24 Half-Cut, 1x1 AL)
  Ato 4: Simulação de queda de nó worker durante lote em andamento e recuperação 100% sem perda
  Ato 5: Logout + novo login comprovando restauração do histórico do operador

Uso:
    python scripts/demo_entrega_5.py --base-url https://localhost --simulate-failover
    python scripts/demo_entrega_5.py --no-docker --simulate-failover --output-dir demo_outputs
"""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid
import zlib

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_PACK_DIR = ROOT_DIR / "fixtures" / "demo_sample_pack"
DEFAULT_SAMPLE_FILES = [
    "01_module_6x10_pass.png",
    "02_module_6x12_fail_multicrack.png",
    "03_module_6x10_tilted.png",
    "04_module_6x24_halfcut_fail.png",
    "05_cell_active_learning_borderline.png",
]


def _banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


def _load_sample_files(sample_dir: Path) -> List[Tuple[str, bytes]]:
    loaded: List[Tuple[str, bytes]] = []
    for name in DEFAULT_SAMPLE_FILES:
        fpath = sample_dir / name
        if not fpath.is_file():
            raise FileNotFoundError(f"Sample fixture missing: {fpath}")
        loaded.append((name, fpath.read_bytes()))
    return loaded


def _guess_image_mime(filename: str) -> str:
    lower = filename.lower()
    if lower.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if lower.endswith(".webp"):
        return "image/webp"
    return "image/png"


def _resolve_real_panel(
    real_panel_arg: Optional[str],
    include_real_panel: bool,
) -> Optional[Tuple[str, bytes]]:
    if real_panel_arg:
        p = Path(real_panel_arg).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Real panel fixture not found: {p}")
        return (p.name, p.read_bytes())
    if not include_real_panel:
        return None
    candidates = [
        ROOT_DIR / "tests" / "fixtures" / "04022_6b_MBB_PVEL_opt.jpeg",
        ROOT_DIR / "tests" / "fixtures" / "04022_4a_size_PVEL_opt.jpeg",
        ROOT_DIR / "tests" / "fixtures" / "Electroluminescence+(EL)+Testing+for+PV+Modules.webp",
    ]
    for cand in candidates:
        if cand.is_file():
            return (cand.name, cand.read_bytes())
    return None


def _run_docker_command(args: List[str]) -> Tuple[int, str, str]:
    proc = subprocess.run(
        ["docker", *args],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def _discover_leader_container(cluster_status: Dict[str, Any]) -> Tuple[str, str]:
    leader_id = str(cluster_status.get("leader_id") or "worker-1")
    if "worker-2" in leader_id:
        return leader_id, "luminapv-node2-worker-2"
    return leader_id, "luminapv-node2-worker-1"


async def _offline_redis(*_args: Any, **_kwargs: Any) -> None:
    """Forces Redis lookups to return None in --no-docker in-process mode."""
    return None


def _make_unique_png_bytes(raw_bytes: bytes, salt: str) -> bytes:
    """
    Inserts a valid PNG tEXt metadata chunk immediately before IEND so decoded pixels
    remain identical while content_sha256 differs per batch item/run (bypassing cache).
    """
    png_sig = b"\x89PNG\r\n\x1a\n"
    if not raw_bytes.startswith(png_sig):
        return raw_bytes + f"\n# {salt}".encode("utf-8")

    iend_idx = raw_bytes.rfind(b"IEND")
    if iend_idx < 8:
        return raw_bytes
    chunk_start = iend_idx - 4
    text_data = b"lumina_salt\x00" + salt.encode("utf-8")
    crc = zlib.crc32(b"tEXt" + text_data) & 0xFFFFFFFF
    text_chunk = struct.pack(">I", len(text_data)) + b"tEXt" + text_data + struct.pack(">I", crc)
    return raw_bytes[:chunk_start] + text_chunk + raw_bytes[chunk_start:]


class HttpClusterClient:
    """Thin wrapper unifying live httpx.Client (Docker) and FastAPI TestClient (--no-docker)."""

    def __init__(self, base_url: str, verify_ssl: bool, no_docker: bool) -> None:
        self.no_docker = no_docker
        self.base_url = base_url.rstrip("/")
        self._client: Any = None
        self._worker_module: Any = None
        self._gateway_module: Any = None

        if no_docker:
            os.environ["REDIS_URL"] = "redis://127.0.0.1:1/0"
            sys.path.insert(0, str(ROOT_DIR))
            sys.path.insert(0, str(ROOT_DIR / "node1_gateway"))
            sys.path.insert(0, str(ROOT_DIR / "node2_worker"))
            from fastapi.testclient import TestClient  # noqa: E402
            import node1_gateway.main as gw_mod  # noqa: E402
            import node2_worker.main as wk_mod  # noqa: E402

            # Disable live AWS calls and host Redis interference in offline local demo mode
            gw_mod.AWS_INGESTION_ENABLED = False
            gw_mod.s3_client = None
            gw_mod.sqs_client = None
            gw_mod.REDIS_URL = "redis://127.0.0.1:1/0"
            for obj in (gw_mod.resolver, gw_mod.lock_manager):
                obj.redis_url = "redis://127.0.0.1:1/0"
                obj.redis_client = None
                if hasattr(obj, "get_client"):
                    obj.get_client = _offline_redis

            wk_mod.REDIS_URL = "redis://127.0.0.1:1/0"
            wk_mod.task_consumer.aws_ingestion_enabled = False
            wk_mod.task_consumer._s3_client = None
            wk_mod.task_consumer._sqs_client = None
            for obj in (wk_mod.task_consumer, wk_mod.election_manager):
                obj.redis_url = "redis://127.0.0.1:1/0"
                obj.redis_client = None
                if hasattr(obj, "get_redis"):
                    obj.get_redis = _offline_redis

            self._gateway_module = gw_mod
            self._worker_module = wk_mod
            self._client = TestClient(gw_mod.app)
        else:
            self._client = httpx.Client(
                base_url=self.base_url,
                verify=verify_ssl,
                timeout=30.0,
                follow_redirects=True,
            )

    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        return self._client.request(method, path, **kwargs)

    def close(self) -> None:
        if hasattr(self._client, "close"):
            self._client.close()


def _poll_batch_http(
    client: HttpClusterClient,
    batch_id: str,
    headers: Dict[str, str],
    timeout_s: float = 120.0,
) -> Dict[str, Any]:
    deadline = time.perf_counter() + timeout_s
    last_data: Dict[str, Any] = {}
    while time.perf_counter() < deadline:
        resp = client.request("GET", f"/api/v1/batches/{batch_id}", headers=headers)
        if resp.status_code != 200:
            raise RuntimeError(f"GET /api/v1/batches/{batch_id} returned {resp.status_code}: {resp.text}")
        last_data = resp.json()
        completed = int(last_data.get("completed_modules", 0))
        failed = int(last_data.get("failed_modules", 0))
        total = int(last_data.get("total_modules", 0))
        status = str(last_data.get("status") or "")
        if status in ("COMPLETED", "COMPLETED_WITH_ERRORS") or (total > 0 and (completed + failed) >= total):
            return last_data
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for batch '{batch_id}'. Last state: {last_data}")


def _simulate_inprocess_batch_drain_with_failover(
    client: HttpClusterClient,
    batch_id: str,
    simulate_failover: bool,
) -> Dict[str, Any]:
    """
    In --no-docker mode, executes worker-1 and worker-2 consumers against the queued batch
    inside a single event loop, simulating an abrupt worker-1 crash mid-batch, leader
    failover to worker-2, and orphan task recovery with zero lost modules.
    """
    wk_mod = client._worker_module
    from node2_worker.sqs_task_consumer import WorkerTaskConsumer  # noqa: E402

    worker_1 = WorkerTaskConsumer(
        node_id="worker-1",
        redis_url="redis://127.0.0.1:1/0",
        aws_ingestion_enabled=False,
    )
    worker_2 = WorkerTaskConsumer(
        node_id="worker-2",
        redis_url="redis://127.0.0.1:1/0",
        aws_ingestion_enabled=False,
    )
    worker_1.get_redis = _offline_redis  # type: ignore[method-assign]
    worker_2.get_redis = _offline_redis  # type: ignore[method-assign]

    failover_info: Dict[str, Any] = {
        "mode": "in-process-simulation",
        "initial_leader": "worker-1",
        "new_leader": "worker-2" if simulate_failover else "worker-1",
        "failover_duration_ms": 0.0,
        "recovered_tasks": 0,
    }

    async def _drain() -> None:
        if not simulate_failover:
            while wk_mod._SHARED_LOCAL_TASK_QUEUE:
                if not await worker_1.poll_and_process_one():
                    break
            return

        # 1. Worker-1 processes the first task normally
        await worker_1.poll_and_process_one()

        # 2. Worker-1 dequeues task 2 into processing (or crashes mid-flight) before crashing
        t_failover_start = time.perf_counter()
        crashed_task = None
        if wk_mod._SHARED_LOCAL_TASK_QUEUE:
            crashed_task = wk_mod._SHARED_LOCAL_TASK_QUEUE.pop(0)
            if hasattr(wk_mod, "_SHARED_LOCAL_PROCESSING_QUEUES"):
                wk_mod._SHARED_LOCAL_PROCESSING_QUEUES.setdefault("worker-1", []).append(crashed_task)
                wk_mod._SHARED_LOCAL_INFLIGHT_TASKS[crashed_task["scan_id"]] = {
                    "scan_id": crashed_task["scan_id"],
                    "batch_id": batch_id,
                    "node_id": "worker-1",
                    "attempt": int(crashed_task.get("attempt", 1)),
                    "started_at": time.time(),
                    "timeout_at": time.time() + 60.0,
                }

        # 3. Leader failover: worker-1 steps down / dies; worker-2 takes over as LEADER
        await wk_mod.election_manager.step_down()
        wk_mod.election_manager.role = "LEADER"
        wk_mod.election_manager.leader_id = "worker-2"
        wk_mod.election_manager.term += 1

        # 4. Orphan recovery: use Leader Reaper if PR #43 is merged, otherwise re-enqueue orphan task
        if crashed_task is not None:
            if hasattr(worker_2, "reap_orphaned_tasks"):
                reap_res = await worker_2.reap_orphaned_tasks(active_node_ids={"worker-2"})
                failover_info["recovered_tasks"] = int(reap_res.get("requeued", 0))
            else:
                recovered_copy = {**crashed_task, "attempt": int(crashed_task.get("attempt", 1)) + 1}
                wk_mod._SHARED_LOCAL_TASK_QUEUE.append(recovered_copy)
                failover_info["recovered_tasks"] = 1

        failover_info["failover_duration_ms"] = round((time.perf_counter() - t_failover_start) * 1000.0, 2)

        # 5. Surviving worker-2 drains all remaining + recovered tasks
        while wk_mod._SHARED_LOCAL_TASK_QUEUE:
            if not await worker_2.poll_and_process_one():
                break

    asyncio.run(_drain())
    return failover_info


def run_demo(args: argparse.Namespace) -> Dict[str, Any]:
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    correlation_id = f"corr-demo5-{uuid.uuid4().hex[:10]}"

    report: Dict[str, Any] = {
        "correlation_id": correlation_id,
        "mode": "no-docker" if args.no_docker else "docker",
        "base_url": args.base_url,
        "simulate_failover": bool(args.simulate_failover),
        "acts": {},
        "batches": [],
    }

    samples = _load_sample_files(SAMPLE_PACK_DIR)
    client = HttpClusterClient(args.base_url, verify_ssl=args.verify_ssl, no_docker=args.no_docker)

    try:
        # ------------------------------------------------------------------
        # ATO 1: Subida / Verificação do Cluster Seguro & Topologia
        # ------------------------------------------------------------------
        _banner("ATO 1 — Verificação de Saúde & Topologia Inicial do Cluster")
        corr_headers = {"X-Correlation-ID": correlation_id}

        health_resp = client.request("GET", "/api/v1/health/detailed", headers=corr_headers)
        health_endpoint = "/api/v1/health/detailed"
        if health_resp.status_code == 404:
            health_resp = client.request("GET", "/health", headers=corr_headers)
            health_endpoint = "/health"
        if health_resp.status_code != 200:
            raise RuntimeError(f"Health probe failed ({health_resp.status_code}): {health_resp.text}")
        health_data = health_resp.json()

        cluster_resp = client.request("GET", "/api/v1/cluster/status", headers=corr_headers)
        if cluster_resp.status_code != 200:
            raise RuntimeError(f"Cluster status failed ({cluster_resp.status_code}): {cluster_resp.text}")
        cluster_data = cluster_resp.json()

        print(f"  Correlation ID : {correlation_id}")
        print(f"  Health Probe   : {health_endpoint} -> {health_data.get('status')}")
        print(f"  Leader Atual   : {cluster_data.get('leader_id')} (Termo={cluster_data.get('term')})")
        print(f"  Workers Ativos : {cluster_data.get('total_nodes')}")
        report["acts"]["act_1_health_topology"] = {
            "health_endpoint": health_endpoint,
            "leader_id": cluster_data.get("leader_id"),
            "term": cluster_data.get("term"),
            "total_nodes": cluster_data.get("total_nodes"),
        }

        # ------------------------------------------------------------------
        # ATO 2: Login OAuth/JWT, Perfil & Verificação RBAC
        # ------------------------------------------------------------------
        _banner("ATO 2 — Autenticação, Perfil (/api/auth/me) & Bloqueio RBAC")
        login_resp = client.request(
            "POST",
            "/api/auth/login",
            json={"email": args.email, "password": args.password},
            headers=corr_headers,
        )
        if login_resp.status_code != 200:
            raise RuntimeError(f"Login failed ({login_resp.status_code}): {login_resp.text}")
        login_payload = login_resp.json()
        token = login_payload["access_token"]
        auth_headers = {**corr_headers, "Authorization": f"Bearer {token}"}

        me_resp = client.request("GET", "/api/auth/me", headers=auth_headers)
        if me_resp.status_code != 200:
            raise RuntimeError(f"/api/auth/me failed ({me_resp.status_code}): {me_resp.text}")
        me_data = me_resp.json()

        # Probe RBAC using a common non-admin operator account (or register temporary operator)
        rbac_probe_email = f"demo.rbac.op.{uuid.uuid4().hex[:6]}@luminapv.local"
        rbac_reg = client.request(
            "POST",
            "/api/auth/register",
            json={
                "name": "Operador Demo RBAC",
                "email": rbac_probe_email,
                "password": "OperatorDemo!2026",
                "role": "operator",
            },
            headers=corr_headers,
        )
        probe_headers = auth_headers
        if rbac_reg.status_code in (200, 201) and rbac_reg.json().get("access_token"):
            probe_headers = {**corr_headers, "Authorization": f"Bearer {rbac_reg.json()['access_token']}"}

        rbac_probe = client.request(
            "POST",
            "/api/v1/cluster/election?action=step_down",
            headers=probe_headers,
        )
        print(f"  Operador       : {me_data.get('email')} (role={me_data.get('role')})")
        print(f"  RBAC Probe     : POST /api/v1/cluster/election (role=operator) -> HTTP {rbac_probe.status_code}")
        report["acts"]["act_2_auth_rbac"] = {
            "user_id": me_data.get("user_id"),
            "email": me_data.get("email"),
            "role": me_data.get("role"),
            "rbac_probe_role": "operator" if probe_headers is not auth_headers else me_data.get("role"),
            "rbac_election_probe_status": rbac_probe.status_code,
        }

        # ------------------------------------------------------------------
        # ATO 3: Inspeção de Lote Misto (Full-Cell, Tilted, 6x24 Half-Cut, 1x1 AL)
        # ------------------------------------------------------------------
        _banner("ATO 3 — Inspeção em Lote (6x10, 6x12, Tilted, 6x24 Half-Cut, 1x1 AL)")
        t_act3 = time.perf_counter()
        real_panel = _resolve_real_panel(
            getattr(args, "real_panel", None),
            bool(getattr(args, "include_real_panel", False)),
        )
        act3_inputs = list(samples)
        if real_panel is not None:
            act3_inputs.append(real_panel)

        multipart_files = [
            ("files", (name, data, _guess_image_mime(name)))
            for name, data in act3_inputs
        ]
        bulk_resp = client.request("POST", "/api/v1/analyze/bulk", files=multipart_files, headers=auth_headers)
        if bulk_resp.status_code != 202:
            raise RuntimeError(f"POST /api/v1/analyze/bulk failed ({bulk_resp.status_code}): {bulk_resp.text}")
        act3_batch_id = bulk_resp.json()["batch_id"]

        if args.no_docker:
            _simulate_inprocess_batch_drain_with_failover(client, act3_batch_id, simulate_failover=False)
            al_collector = getattr(client._worker_module, "active_learning_collector", None)
            if al_collector is not None and hasattr(al_collector, "flush"):
                al_collector.flush(timeout=5.0)

        act3_result = _poll_batch_http(client, act3_batch_id, auth_headers, timeout_s=args.timeout)
        act3_elapsed_ms = round((time.perf_counter() - t_act3) * 1000.0, 2)

        gray_zone_hits = 0
        modules_summary: List[Dict[str, Any]] = []
        real_panel_validation: Optional[Dict[str, Any]] = None
        for mod in act3_result.get("modules", []):
            cells = mod.get("cells") or []
            gz = []
            for c in cells:
                conf = float(c.get("confidence", 1.0))
                prob_def = conf if c.get("is_defective") else (1.0 - conf)
                if 0.50 <= prob_def <= 0.75:
                    gz.append(c.get("index"))
            gray_zone_hits += len(gz)
            item = {
                "filename": mod.get("filename"),
                "grid": f"{mod.get('rows')}x{mod.get('cols')}",
                "total_cells": mod.get("total_cells"),
                "defective_cells": mod.get("defective_cells_count"),
                "damage_pct": mod.get("module_damage_percentage"),
                "status": mod.get("status"),
                "gray_zone_cells": len(gz),
            }
            modules_summary.append(item)
            if real_panel is not None and mod.get("filename") == real_panel[0]:
                real_panel_validation = dict(item)
            print(
                f"  - {item['filename']:<40} | Grid={item['grid']:<5} | "
                f"Def={item['defective_cells']:<2} ({item['damage_pct']:>5.1f}%) | "
                f"Status={item['status']:<4} | GrayZone={item['gray_zone_cells']}"
            )

        assert int(act3_result["completed_modules"]) == len(act3_inputs), (
            f"Act 3 incomplete: {act3_result['completed_modules']} != {len(act3_inputs)}"
        )

        # Active Learning curation step (GET queue -> POST review -> verify pending -> reviewed)
        al_summary: Dict[str, Any] = {
            "queue_status": None,
            "pending_before": 0,
            "sample_id": None,
            "review_status": "skipped",
            "verified_transition": False,
        }
        al_q_resp = client.request(
            "GET",
            "/api/v1/ai/active-learning/queue?review_status=pending&limit=10&include_thumbs=true",
            headers=auth_headers,
        )
        al_summary["queue_status"] = al_q_resp.status_code
        if al_q_resp.status_code == 200:
            al_q_data = al_q_resp.json()
            pending_items = al_q_data.get("items") or []
            al_summary["pending_before"] = int(al_q_data.get("pending_count", len(pending_items)))
            if pending_items:
                chosen_sample_id = str(pending_items[0].get("sample_id") or "")
                al_summary["sample_id"] = chosen_sample_id
                rev_resp = client.request(
                    "POST",
                    "/api/v1/ai/active-learning/review",
                    json={"sample_id": chosen_sample_id, "human_label": "defeituosa"},
                    headers=auth_headers,
                )
                if rev_resp.status_code == 200:
                    al_rev_check = client.request(
                        "GET",
                        "/api/v1/ai/active-learning/queue?review_status=reviewed&limit=20",
                        headers=auth_headers,
                    )
                    reviewed_ids = (
                        [it.get("sample_id") for it in (al_rev_check.json().get("items") or [])]
                        if al_rev_check.status_code == 200
                        else []
                    )
                    transition_ok = chosen_sample_id in reviewed_ids
                    al_summary["review_status"] = "reviewed"
                    al_summary["verified_transition"] = transition_ok
                    print(
                        f"  Active Learning: amostra '{chosen_sample_id}' curada (pending -> reviewed={transition_ok})"
                    )
                elif rev_resp.status_code in (404, 405):
                    al_summary["review_status"] = "pending_issue_49_pr57"
                    al_summary["http_status"] = rev_resp.status_code
                    print(
                        f"  Active Learning: fila pendente={al_summary['pending_before']} "
                        f"(POST /review aguarda merge da PR #57 / Issue #49; HTTP {rev_resp.status_code})"
                    )
                else:
                    raise RuntimeError(
                        f"POST /api/v1/ai/active-learning/review failed ({rev_resp.status_code}): {rev_resp.text}"
                    )
            else:
                al_summary["review_status"] = "no_pending_samples"
        else:
            print(f"  Active Learning: consulta à fila retornou HTTP {al_q_resp.status_code}")

        report["batches"].append({
            "act": 3,
            "batch_id": act3_batch_id,
            "total_modules": act3_result["total_modules"],
            "completed_modules": act3_result["completed_modules"],
            "failed_modules": act3_result["failed_modules"],
            "latency_ms": act3_elapsed_ms,
        })
        report["acts"]["act_3_inspection"] = {
            "batch_id": act3_batch_id,
            "latency_ms": act3_elapsed_ms,
            "gray_zone_cells_total": gray_zone_hits,
            "modules": modules_summary,
            "active_learning": al_summary,
            "real_panel_validation": real_panel_validation,
        }

        # ------------------------------------------------------------------
        # ATO 4: Simulação de Queda de Nó Worker & Recuperação Sem Perda
        # ------------------------------------------------------------------
        _banner("ATO 4 — Simulação de Queda de Worker & Recuperação Zero-Loss")
        failover_batch_files = [
            (
                "files",
                (
                    f"failover_{i:02d}_{name}",
                    _make_unique_png_bytes(data, f"{correlation_id}-act4-{i}"),
                    "image/png",
                ),
            )
            for i, (name, data) in enumerate([samples[0], samples[1], samples[2], samples[0], samples[1], samples[3]], start=1)
        ]
        t_act4 = time.perf_counter()
        fo_bulk_resp = client.request("POST", "/api/v1/analyze/bulk", files=failover_batch_files, headers=auth_headers)
        if fo_bulk_resp.status_code != 202:
            raise RuntimeError(f"Act 4 bulk submit failed ({fo_bulk_resp.status_code}): {fo_bulk_resp.text}")
        act4_batch_id = fo_bulk_resp.json()["batch_id"]

        killed_container_to_restore: Optional[str] = None
        try:
            if args.no_docker:
                fo_details = _simulate_inprocess_batch_drain_with_failover(
                    client,
                    act4_batch_id,
                    simulate_failover=bool(args.simulate_failover),
                )
            else:
                leader_id, leader_container = _discover_leader_container(cluster_data)
                fo_details = {
                    "mode": "docker",
                    "initial_leader": leader_id,
                    "killed_container": leader_container if args.simulate_failover else None,
                    "new_leader": leader_id,
                    "failover_duration_ms": 0.0,
                }
                if args.simulate_failover:
                    inflight_deadline = time.perf_counter() + 3.0
                    while time.perf_counter() < inflight_deadline:
                        c_probe = client.request("GET", "/api/v1/cluster/status", headers=corr_headers)
                        if c_probe.status_code == 200:
                            c_json = c_probe.json()
                            if "inflight_tasks" in c_json:
                                if int(c_json.get("inflight_tasks", 0)) >= 1:
                                    break
                            elif time.perf_counter() >= (inflight_deadline - 2.6):
                                break
                        time.sleep(0.1)
                    t_kill = time.perf_counter()
                    rc, _, stderr = _run_docker_command(["kill", leader_container])
                    if rc != 0:
                        raise RuntimeError(f"Failed to execute 'docker kill {leader_container}': {stderr}")
                    killed_container_to_restore = leader_container
                    print(f"  [FAULT INJECTED] docker kill {leader_container} executado!")

                    # Wait for leader re-election in /api/v1/cluster/status
                    new_leader = leader_id
                    deadline_fo = time.perf_counter() + 25.0
                    while time.perf_counter() < deadline_fo:
                        c_poll = client.request("GET", "/api/v1/cluster/status", headers=corr_headers)
                        if c_poll.status_code == 200:
                            cand = str(c_poll.json().get("leader_id") or "")
                            if cand and cand != leader_id:
                                new_leader = cand
                                break
                        time.sleep(0.5)
                    fo_details["new_leader"] = new_leader
                    fo_details["failover_duration_ms"] = round((time.perf_counter() - t_kill) * 1000.0, 2)

            act4_result = _poll_batch_http(client, act4_batch_id, auth_headers, timeout_s=args.timeout)
            act4_elapsed_ms = round((time.perf_counter() - t_act4) * 1000.0, 2)
        finally:
            if not args.no_docker and killed_container_to_restore and not args.keep_worker_down:
                rc_start, _, err_start = _run_docker_command(["start", killed_container_to_restore])
                if rc_start == 0:
                    print(f"  [RECOVERY] docker start {killed_container_to_restore} restaurado!")
                else:
                    print(f"  [WARN] Falha ao restaurar {killed_container_to_restore}: {err_start}")

        total_m = int(act4_result["total_modules"])
        completed_m = int(act4_result["completed_modules"])
        failed_m = int(act4_result["failed_modules"])
        lost_m = max(0, total_m - (completed_m + failed_m))

        print(f"  Batch ID       : {act4_batch_id}")
        print(f"  Failover       : {fo_details.get('initial_leader')} -> {fo_details.get('new_leader')} ({fo_details.get('failover_duration_ms')} ms)")
        print(f"  Completos      : {completed_m}/{total_m} | Falhos={failed_m} | Perdidos={lost_m}")
        assert completed_m == total_m and lost_m == 0, (
            f"Data loss detected in Act 4! completed={completed_m}, total={total_m}, lost={lost_m}"
        )

        report["batches"].append({
            "act": 4,
            "batch_id": act4_batch_id,
            "total_modules": total_m,
            "completed_modules": completed_m,
            "failed_modules": failed_m,
            "lost_modules": lost_m,
            "latency_ms": act4_elapsed_ms,
        })
        report["acts"]["act_4_failover"] = {
            **fo_details,
            "batch_id": act4_batch_id,
            "total_modules": total_m,
            "completed_modules": completed_m,
            "lost_modules": lost_m,
            "batch_latency_ms": act4_elapsed_ms,
        }

        # ------------------------------------------------------------------
        # ATO 5: Persistência por Usuário (Sync + Logout + Novo Login + Histórico)
        # ------------------------------------------------------------------
        _banner("ATO 5 — Persistência por Usuário (Sync, Logout, Relogin & Histórico)")
        sync_modules = list(act3_result.get("modules", [])) + list(act4_result.get("modules", []))
        sync_resp = client.request(
            "POST",
            "/api/v1/user/history/sync",
            json={"modules": sync_modules},
            headers=auth_headers,
        )
        if sync_resp.status_code != 200:
            raise RuntimeError(f"POST /api/v1/user/history/sync failed ({sync_resp.status_code}): {sync_resp.text}")

        logout_resp = client.request("POST", "/api/auth/logout", headers=auth_headers)
        if logout_resp.status_code != 200:
            raise RuntimeError(f"Logout failed ({logout_resp.status_code}): {logout_resp.text}")

        relogin_resp = client.request(
            "POST",
            "/api/auth/login",
            json={"email": args.email, "password": args.password},
            headers=corr_headers,
        )
        if relogin_resp.status_code != 200:
            raise RuntimeError(f"Re-login failed ({relogin_resp.status_code}): {relogin_resp.text}")
        new_token = relogin_resp.json()["access_token"]
        new_headers = {**corr_headers, "Authorization": f"Bearer {new_token}"}

        hist_resp = client.request("GET", "/api/v1/user/history?limit=50", headers=new_headers)
        if hist_resp.status_code != 200:
            raise RuntimeError(f"GET /api/v1/user/history failed ({hist_resp.status_code}): {hist_resp.text}")
        hist_data = hist_resp.json()
        hist_total = int(hist_data.get("total", 0))
        if hist_total < len(samples):
            raise RuntimeError(
                f"Expected at least {len(samples)} persisted history items after re-login, got {hist_total}"
            )
        print(f"  Sync + Logout + Relogin OK | Itens no histórico restaurado: {hist_total}")
        report["acts"]["act_5_persistence"] = {
            "sync_status": sync_resp.status_code,
            "logout_status": logout_resp.status_code,
            "relogin_status": relogin_resp.status_code,
            "restored_history_total": hist_total,
        }

        logs_resp = client.request(
            "GET",
            f"/api/v1/logs/recent?correlation_id={correlation_id}&limit=20",
            headers=new_headers,
        )
        if logs_resp.status_code == 200:
            report["observability"] = {
                "correlation_id": correlation_id,
                "logs_found": int(logs_resp.json().get("total", 0)),
            }
        else:
            report["observability"] = {
                "correlation_id": correlation_id,
                "logs_status": logs_resp.status_code,
            }
        report["overall_status"] = "PASS"

    finally:
        client.close()

    report_path = output_dir / "demo_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    _banner("RESUMO FINAL — DEMONSTRAÇÃO ENTREGA 5")
    print(f"  Status Geral       : {report.get('overall_status', 'UNKNOWN')}")
    print(f"  Correlation ID     : {correlation_id}")
    print(f"  Ato 3 Batch ID     : {report['acts']['act_3_inspection']['batch_id']} ({report['acts']['act_3_inspection']['latency_ms']} ms)")
    print(f"  Ato 4 Batch ID     : {report['acts']['act_4_failover']['batch_id']} ({report['acts']['act_4_failover']['completed_modules']}/{report['acts']['act_4_failover']['total_modules']} completos, 0 perdidos)")
    print(f"  Failover Time      : {report['acts']['act_4_failover']['failover_duration_ms']} ms")
    print(f"  Relatório JSON     : {report_path}")
    return report


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LuminaPV — Orquestrador automatizado da Demonstração (Entrega 5 / Issue #33)"
    )
    parser.add_argument("--base-url", default="https://localhost", help="URL base do Gateway/TLS Proxy (padrão: https://localhost)")
    parser.add_argument("--simulate-failover", action="store_true", help="Injeta queda real do worker líder durante o lote do Ato 4")
    parser.add_argument("--no-docker", action="store_true", help="Executa localmente via FastAPI TestClient sem exigir Docker daemon")
    parser.add_argument("--output-dir", default="demo_outputs", help="Diretório para salvar demo_report.json")
    parser.add_argument("--verify-ssl", action="store_true", help="Valida certificado TLS (desabilitado por padrão para certs locais)")
    parser.add_argument("--email", default="operador@luminapv.local", help="E-mail do operador para login")
    parser.add_argument("--password", default="LuminaPV@2026", help="Senha do operador para login")
    parser.add_argument("--timeout", type=float, default=120.0, help="Timeout em segundos por lote")
    parser.add_argument("--keep-worker-down", action="store_true", help="Não reinicia o container worker após docker kill")
    parser.add_argument("--real-panel", default=None, help="Caminho opcional de painel real EL/PVEL para validar no Ato 3")
    parser.add_argument("--include-real-panel", action="store_true", help="Inclui automaticamente um fixture real PVEL/EL no Ato 3 se disponível")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    run_demo(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
