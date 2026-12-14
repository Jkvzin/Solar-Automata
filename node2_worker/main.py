"""
Node 2: Computer Vision Worker Service (FastAPI + OpenCV + SciPy + YOLOv8-cls)
==============================================================================
Exposes internal REST endpoint POST /api/v1/process-module for automated,
in-memory optical diagnostic inspection of photovoltaic electroluminescence scans,
performs periodic service discovery self-registration (heartbeat) in Redis,
and manages distributed Primary-Backup result replication & inference caching.
"""

import asyncio
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import json
import logging
import os
import socket
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import redis.asyncio as aioredis

from cv_engine import (
    evaluate_module,
    generate_module_id,
    get_model_sha256,
    get_yolo_defect_threshold,
    ModuleResult,
)

try:
    from node2_worker.active_learning import active_learning_collector
except ImportError:
    from active_learning import active_learning_collector

try:
    from node2_worker.sqs_task_consumer import (
        WorkerTaskConsumer,
        _SHARED_LOCAL_RAW_STORAGE,
        _SHARED_LOCAL_TASK_QUEUE,
        _SHARED_LOCAL_BATCH_STORE,
        _SHARED_LOCAL_PROCESSING_QUEUES,
        _SHARED_LOCAL_INFLIGHT_TASKS,
        _SHARED_LOCAL_DLQ,
        _SHARED_LOCAL_QUEUE_METRICS,
    )
    from node2_worker.observability import (
        configure_structured_logging,
        correlation_context,
        emit_event,
        metrics_collector,
        new_correlation_id,
        ring_buffer_handler,
        sanitize_correlation_id,
    )
except ImportError:
    from sqs_task_consumer import (
        WorkerTaskConsumer,
        _SHARED_LOCAL_RAW_STORAGE,
        _SHARED_LOCAL_TASK_QUEUE,
        _SHARED_LOCAL_BATCH_STORE,
        _SHARED_LOCAL_PROCESSING_QUEUES,
        _SHARED_LOCAL_INFLIGHT_TASKS,
        _SHARED_LOCAL_DLQ,
        _SHARED_LOCAL_QUEUE_METRICS,
    )
    from observability import (
        configure_structured_logging,
        correlation_context,
        emit_event,
        metrics_collector,
        new_correlation_id,
        ring_buffer_handler,
        sanitize_correlation_id,
    )

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [node2-worker] %(message)s"
)
logger = logging.getLogger("node2_worker")

# -----------------------------------------------------------------------------
# Naming Scheme, Service Discovery & Replication Configuration
# -----------------------------------------------------------------------------
NODE_ID = os.getenv("NODE_ID", "worker-1")
SERVICE_NAME = os.getenv("SERVICE_NAME", "service://luminapv-vision-worker")
WORKER_PORT = int(os.getenv("PORT", "8001"))
WORKER_DNS_NAME = os.getenv("WORKER_DNS_NAME", f"{NODE_ID}.luminapv.local")
REDIS_URL = os.getenv("REDIS_URL", "redis://state.luminapv.local:6379/0")

HEARTBEAT_INTERVAL_SECONDS = float(os.getenv("HEARTBEAT_INTERVAL_SECONDS", "3.0"))
HEARTBEAT_TTL_SECONDS = int(os.getenv("HEARTBEAT_TTL_SECONDS", "10"))
REPLICA_TTL_SECONDS = int(os.getenv("REPLICA_TTL_SECONDS", "3600"))
MAX_LOCAL_REPLICAS = int(os.getenv("MAX_LOCAL_REPLICAS", "500"))

REGISTRY_KEY_PREFIX = "luminapv:services:vision-worker"
REPLICA_KEY_PREFIX = "luminapv:replica:module"
REPLICA_INDEX_KEY = "luminapv:replica:modules:index"
MODEL_HASH_KEY = "luminapv:replica:model:sha256"
LEADER_KEY = "luminapv:leader"
LEADER_TERM_KEY = "luminapv:leader:term"
LEADER_LEASE_TTL_SECONDS = int(os.getenv("LEADER_LEASE_TTL_SECONDS", "8"))
ELECTION_CHECK_INTERVAL_SECONDS = float(os.getenv("ELECTION_CHECK_INTERVAL_SECONDS", "2.0"))

_LUA_RENEW_LEADER = """
local raw = redis.call("GET", KEYS[1])
if not raw then
    return 0
end
local ok, parsed = pcall(cjson.decode, raw)
if not ok or type(parsed) ~= "table" then
    return 0
end
if tostring(parsed["leader_id"] or "") == ARGV[1] and tonumber(parsed["term"] or -1) == tonumber(ARGV[2]) then
    redis.call("SET", KEYS[1], ARGV[3], "EX", tonumber(ARGV[4]))
    return 1
end
return 0
"""

_LUA_STEP_DOWN_LEADER = """
local raw = redis.call("GET", KEYS[1])
if not raw then
    return 0
end
local ok, parsed = pcall(cjson.decode, raw)
if ok and type(parsed) == "table" then
    if tostring(parsed["leader_id"] or "") == ARGV[1] then
        if ARGV[2] == "" or tonumber(parsed["term"] or -1) == tonumber(ARGV[2]) then
            redis.call("DEL", KEYS[1])
            return 1
        end
    end
    return 0
end
if raw == ARGV[1] then
    redis.call("DEL", KEYS[1])
    return 1
end
return 0
"""

AWS_INGESTION_ENABLED = os.getenv("AWS_INGESTION_ENABLED", "false").lower() in ("true", "1", "yes")
AWS_REGION = os.getenv("AWS_DEFAULT_REGION", os.getenv("AWS_REGION", "us-east-2"))
BUCKET_NAME = os.getenv("AWS_S3_BUCKET", "dataset-paineis-solares-joaoguilherme-joaovictor-gustavo-2026")
QUEUE_URL = os.getenv("AWS_SQS_QUEUE_URL", "https://sqs.us-east-2.amazonaws.com/058835009582/fila-imagens-paineis-solares")


class LRUReplicaStore(OrderedDict):
    """
    Armazenamento em memória com política de descarte LRU (Least Recently Used)
    baseado em collections.OrderedDict para evitar crescimento ilimitado de RAM
    no fallback local de réplicas.
    """

    def __init__(self, max_size: int = MAX_LOCAL_REPLICAS, *args: Any, **kwargs: Any) -> None:
        self.max_size: int = max(1, int(max_size))
        super().__init__(*args, **kwargs)

    def __getitem__(self, key: str) -> Dict[str, Any]:
        value = super().__getitem__(key)
        self.move_to_end(key)
        return value

    def get(self, key: str, default: Any = None) -> Any:
        if key in self:
            return self[key]
        return default

    def __setitem__(self, key: str, value: Dict[str, Any]) -> None:
        if key in self:
            self.move_to_end(key)
        super().__setitem__(key, value)
        while len(self) > self.max_size:
            self.popitem(last=False)


# Fallback in-memory stores for standalone or unit-test environments without Redis
_LOCAL_REGISTRY_FALLBACK: Dict[str, Dict[str, Any]] = {}
_LOCAL_REPLICA_STORE: LRUReplicaStore = LRUReplicaStore(max_size=MAX_LOCAL_REPLICAS)
_LOCAL_LEADER_STATE: Dict[str, Any] = {
    "leader_id": None,
    "term": 1,
    "lease_expires_at": 0.0,
}


class WorkerServiceRegistry:
    """
    Gerencia a identidade de nomeação DNS local e o auto-registro periódico
    (heartbeat com TTL) da instância de worker no catálogo distribuído Redis,
    mantendo fallback transparente em memória para testes unitários.
    """

    def __init__(self) -> None:
        self.node_id: str = NODE_ID
        self.service_name: str = SERVICE_NAME
        self.dns_name: str = WORKER_DNS_NAME
        self.port: int = WORKER_PORT
        self.redis_url: str = REDIS_URL
        self.redis_client: Optional[aioredis.Redis] = None
        self.registry_backend: str = "memory-fallback"
        self.heartbeat_count: int = 0
        self.last_seen: Optional[str] = None
        self._task: Optional[asyncio.Task] = None

    def build_node_metadata(self) -> Dict[str, Any]:
        now_iso = datetime.now(timezone.utc).isoformat()
        self.last_seen = now_iso
        hostname = socket.gethostname()
        role = "FOLLOWER"
        term = 1
        leader_id = None
        if "election_manager" in globals() and election_manager is not None:
            role = election_manager.role
            term = election_manager.term
            leader_id = election_manager.leader_id

        return {
            "node_id": self.node_id,
            "service_name": self.service_name,
            "dns_name": self.dns_name,
            "hostname": hostname,
            "host": self.dns_name,
            "port": self.port,
            "endpoint": f"http://{self.dns_name}:{self.port}",
            "role": role,
            "term": term,
            "leader_id": leader_id,
            "status": "ONLINE",
            "model_sha256": get_model_sha256(),
            "yolo_defect_threshold": get_yolo_defect_threshold(),
            "last_seen": now_iso,
            "ttl_seconds": HEARTBEAT_TTL_SECONDS,
            "heartbeat_count": self.heartbeat_count,
            "registry_backend": self.registry_backend,
        }

    async def register_heartbeat(self) -> Dict[str, Any]:
        """
        Registra ou renova o heartbeat deste worker no Redis (com TTL)
        ou no dicionário de fallback em memória caso o Redis não esteja acessível.
        """
        self.heartbeat_count += 1
        metadata = self.build_node_metadata()
        node_key = f"{REGISTRY_KEY_PREFIX}:{self.node_id}"
        index_key = f"{REGISTRY_KEY_PREFIX}:nodes"

        try:
            if self.redis_client is None:
                self.redis_client = aioredis.from_url(
                    self.redis_url,
                    decode_responses=True,
                    socket_connect_timeout=1.0,
                    socket_timeout=1.0,
                )
            await self.redis_client.set(
                node_key,
                json.dumps(metadata),
                ex=HEARTBEAT_TTL_SECONDS,
            )
            await self.redis_client.sadd(index_key, self.node_id)
            self.registry_backend = "redis"
            metadata["registry_backend"] = "redis"
        except Exception as exc:
            self.registry_backend = "memory-fallback"
            metadata["registry_backend"] = "memory-fallback"
            logger.debug(
                f"Redis indisponível em '{self.redis_url}' ({exc}); "
                f"usando registro local em memória para '{self.node_id}'."
            )

        _LOCAL_REGISTRY_FALLBACK[self.node_id] = metadata
        return metadata

    async def _heartbeat_loop(self) -> None:
        logger.info(
            f"Iniciando loop de heartbeat para '{self.node_id}' ({self.dns_name}:{self.port}) -> {self.service_name}"
        )
        while True:
            try:
                await self.register_heartbeat()
                if "replicator" in globals() and replicator is not None:
                    await replicator.sync_model_cache()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(f"Falha no ciclo de heartbeat de '{self.node_id}': {exc}")
            await asyncio.sleep(HEARTBEAT_INTERVAL_SECONDS)

    async def start(self) -> None:
        await self.register_heartbeat()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._heartbeat_loop())

    async def stop(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        if self.redis_client is not None:
            try:
                await self.redis_client.delete(f"{REGISTRY_KEY_PREFIX}:{self.node_id}")
                await self.redis_client.srem(f"{REGISTRY_KEY_PREFIX}:nodes", self.node_id)
                await self.redis_client.close()
            except Exception:
                pass
            self.redis_client = None


class DistributedResultReplicator:
    """
    Gerencia a Replicação Primário-Backup de resultados de inspeção (ModuleResult),
    o cache distribuído de inferência indexado por hash SHA-256 da imagem e a
    verificação de consistência do modelo YOLOv8-cls ('best.pt') entre nós.

    Modelo de Consistência:
      - 'read-your-writes': Leituras subsequentes de um cliente/gateway após a escrita
        de um lote enxergam imediatamente o resultado consolidado no store primário.
      - 'eventual': As réplicas locais de cada worker sincronizam assincronamente
        os artefatos replicados sob demanda e em background.
    """

    def __init__(self, service_registry: WorkerServiceRegistry) -> None:
        self.registry = service_registry
        self.consistency_model: str = "read-your-writes"
        self.replication_strategy: str = "primary-backup"
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.cache_invalidations: int = 0
        self._active_model_sha256: Optional[str] = None

    async def sync_model_cache(self, force: bool = False) -> Dict[str, Any]:
        """
        Detecta atualização dos pesos do modelo (best.pt / cv_engine / threshold) e
        invalida/atualiza proativamente a cache local (LRUReplicaStore) e distribuída
        (Redis), sincronizando MODEL_HASH_KEY para evitar inferências obsoletas.
        """
        current_hash = get_model_sha256()
        client = self.registry.redis_client

        remote_hash: Optional[str] = None
        if client is not None:
            try:
                raw_remote = await client.get(MODEL_HASH_KEY)
                if raw_remote:
                    remote_hash = (
                        raw_remote.decode("utf-8")
                        if isinstance(raw_remote, (bytes, bytearray))
                        else str(raw_remote)
                    )
            except Exception:
                remote_hash = None

        local_changed = (
            self._active_model_sha256 is not None
            and self._active_model_sha256 != current_hash
        )
        remote_changed = bool(remote_hash and remote_hash != current_hash)
        has_stale_local = any(
            isinstance(v, dict)
            and bool(v.get("model_sha256"))
            and v.get("model_sha256") != current_hash
            for v in list(_LOCAL_REPLICA_STORE.values())
        )

        purged_local = 0
        purged_redis = 0
        updated = bool(force or local_changed or remote_changed or has_stale_local)

        if updated:
            stale_local_keys = [
                k for k, v in list(_LOCAL_REPLICA_STORE.items())
                if force
                or (
                    isinstance(v, dict)
                    and bool(v.get("model_sha256"))
                    and v.get("model_sha256") != current_hash
                )
            ]
            for k in stale_local_keys:
                if _LOCAL_REPLICA_STORE.pop(k, None) is not None:
                    purged_local += 1

            if client is not None:
                try:
                    raw_members = await client.smembers(REPLICA_INDEX_KEY) or []
                    for raw_m in raw_members:
                        member = (
                            raw_m.decode("utf-8")
                            if isinstance(raw_m, (bytes, bytearray))
                            else str(raw_m)
                        )
                        candidate_keys = [
                            f"{REPLICA_KEY_PREFIX}:{member}",
                            f"{REPLICA_KEY_PREFIX}:{member}:yolo=1",
                            f"{REPLICA_KEY_PREFIX}:{member}:yolo=0",
                        ]
                        remaining_valid = 0
                        for rkey in candidate_keys:
                            raw_val = await client.get(rkey)
                            if not raw_val:
                                continue
                            val_str = (
                                raw_val.decode("utf-8")
                                if isinstance(raw_val, (bytes, bytearray))
                                else str(raw_val)
                            )
                            is_stale = force
                            if not is_stale:
                                try:
                                    parsed = json.loads(val_str)
                                    cached_h = parsed.get("model_sha256") if isinstance(parsed, dict) else None
                                    if cached_h and cached_h != current_hash:
                                        is_stale = True
                                except Exception:
                                    is_stale = True
                            if is_stale:
                                await client.delete(rkey)
                                purged_redis += 1
                            else:
                                remaining_valid += 1
                        if remaining_valid == 0:
                            await client.srem(REPLICA_INDEX_KEY, member)
                    await client.set(MODEL_HASH_KEY, current_hash)
                except Exception as exc:
                    logger.debug(f"Falha ao sincronizar cache Redis após atualização do modelo: {exc}")

            self.cache_invalidations += (purged_local + purged_redis)
            logger.info(
                f"Modelo atualizado detectado (hash={current_hash[:12]}): "
                f"cache sincronizada (removidos local={purged_local}, redis={purged_redis})."
            )
        elif client is not None and remote_hash is None:
            try:
                await client.set(MODEL_HASH_KEY, current_hash)
            except Exception:
                pass

        self._active_model_sha256 = current_hash
        return {
            "model_sha256": current_hash,
            "updated": updated,
            "purged_local": purged_local,
            "purged_redis": purged_redis,
        }

    async def replicate_result(self, result: ModuleResult, use_yolo: bool = True) -> ModuleResult:
        """
        Persiste e replica o ModuleResult no store distribuído (Redis) e na réplica local
        deste worker, marcando 'replicated=True' e registrando o hash do modelo.
        """
        content_key = f"{result.content_sha256}:yolo={int(use_yolo)}"
        redis_key = f"{REPLICA_KEY_PREFIX}:{content_key}"
        result.replicated = True
        result.consistency_model = self.consistency_model
        payload_dict = json.loads(result.model_dump_json())

        # 1. Atualiza réplica local em memória (garantindo Read-Your-Writes local imediato)
        _LOCAL_REPLICA_STORE[content_key] = payload_dict
        if use_yolo and result.content_sha256:
            _LOCAL_REPLICA_STORE[result.content_sha256] = payload_dict

        # 2. Propaga para o store distribuído Redis (Primary-Backup store compartilhado)
        client = self.registry.redis_client
        if client is not None:
            try:
                await client.set(
                    redis_key,
                    json.dumps(payload_dict),
                    ex=REPLICA_TTL_SECONDS
                )
                if result.content_sha256:
                    if use_yolo:
                        await client.set(
                            f"{REPLICA_KEY_PREFIX}:{result.content_sha256}",
                            json.dumps(payload_dict),
                            ex=REPLICA_TTL_SECONDS
                        )
                    await client.sadd(REPLICA_INDEX_KEY, result.content_sha256)
                if result.model_sha256:
                    await client.set(MODEL_HASH_KEY, result.model_sha256)
            except Exception as exc:
                logger.debug(f"Replicação Redis em fallback local para '{content_key}': {exc}")

        return result

    async def get_cached_result(
        self,
        image_bytes: bytes,
        filename: str,
        use_yolo: bool = True
    ) -> Optional[ModuleResult]:
        """
        Consulta o cache distribuído de inferência (Redis -> Réplica Local).
        Valida se o 'model_sha256' do registro corresponde exatamente ao 'best.pt'
        ativo neste worker para evitar inferências obsoletas (model drift).
        """
        content_sha256 = hashlib.sha256(image_bytes).hexdigest()
        content_key = f"{content_sha256}:yolo={int(use_yolo)}"
        redis_key = f"{REPLICA_KEY_PREFIX}:{content_key}"
        await self.sync_model_cache()
        current_model_hash = get_model_sha256()

        raw_data: Optional[Dict[str, Any]] = None

        # 1. Tenta buscar do store compartilhado Redis
        client = self.registry.redis_client
        if client is not None:
            try:
                cached_str = await client.get(redis_key)
                if cached_str:
                    raw_data = json.loads(cached_str)
                    # Sincroniza réplica local (Consistência Eventual)
                    _LOCAL_REPLICA_STORE[content_key] = raw_data
                    if use_yolo:
                        _LOCAL_REPLICA_STORE[content_sha256] = raw_data
            except Exception:
                raw_data = None

        # 2. Fallback para a réplica local em memória
        if raw_data is None and content_key in _LOCAL_REPLICA_STORE:
            raw_data = dict(_LOCAL_REPLICA_STORE[content_key])

        if raw_data is None:
            self.cache_misses += 1
            return None

        # Validação de consistência de versão de pesos do modelo IA
        cached_model_hash = raw_data.get("model_sha256")
        if cached_model_hash and cached_model_hash != current_model_hash:
            logger.info(
                f"Invalidando cache para '{filename}': hash do modelo mudou "
                f"({cached_model_hash[:8]} != {current_model_hash[:8]})"
            )
            _LOCAL_REPLICA_STORE.pop(content_key, None)
            if use_yolo:
                _LOCAL_REPLICA_STORE.pop(content_sha256, None)
            if client is not None:
                try:
                    await client.delete(redis_key)
                    if use_yolo:
                        await client.delete(f"{REPLICA_KEY_PREFIX}:{content_sha256}")
                except Exception:
                    pass
            self.cache_invalidations += 1
            self.cache_misses += 1
            return None

        cloned = dict(raw_data)
        cloned["filename"] = filename
        cloned["module_id"] = generate_module_id(filename)
        cloned["replicated"] = True
        cloned["cache_hit"] = True
        cloned["consistency_model"] = self.consistency_model
        try:
            result_obj = ModuleResult(**cloned)
        except Exception as exc:
            logger.warning(
                f"Invalidando cache para '{filename}' devido a incompatibilidade de schema ({exc}); "
                f"tratando como cache miss."
            )
            _LOCAL_REPLICA_STORE.pop(content_key, None)
            _LOCAL_REPLICA_STORE.pop(content_sha256, None)
            self.cache_misses += 1
            return None

        self.cache_hits += 1
        return result_obj

    async def get_replica_by_sha256(
        self,
        content_sha256: str,
        use_yolo: Optional[bool] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Recupera uma réplica específica pelo seu hash SHA-256 de conteúdo,
        validando model_sha256 para evitar servir inferências obsoletas (model drift).
        Quando use_yolo é informado, consulta prioritariamente a chave qualificada `:yolo=<0|1>`.
        """
        current_model_hash = get_model_sha256()
        if use_yolo is True:
            lookup_keys = [f"{content_sha256}:yolo=1", content_sha256]
        elif use_yolo is False:
            lookup_keys = [f"{content_sha256}:yolo=0"]
        else:
            lookup_keys = [
                content_sha256,
                f"{content_sha256}:yolo=1",
                f"{content_sha256}:yolo=0",
            ]
        data: Optional[Dict[str, Any]] = None
        matched_key: Optional[str] = None
        client = self.registry.redis_client
        if client is not None:
            for lk in lookup_keys:
                try:
                    raw = await client.get(f"{REPLICA_KEY_PREFIX}:{lk}")
                    if raw:
                        data = json.loads(raw)
                        _LOCAL_REPLICA_STORE[lk] = data
                        matched_key = lk
                        break
                except Exception:
                    pass
        if data is None:
            for lk in lookup_keys:
                candidate = _LOCAL_REPLICA_STORE.get(lk)
                if isinstance(candidate, dict):
                    data = candidate
                    matched_key = lk
                    break
        if not isinstance(data, dict):
            return None
        cached_model_hash = data.get("model_sha256")
        if cached_model_hash and cached_model_hash != current_model_hash:
            if matched_key:
                _LOCAL_REPLICA_STORE.pop(matched_key, None)
            return None
        return data

    async def get_replication_stats(self) -> Dict[str, Any]:
        """
        Retorna telemetria consolidada sobre replicação de dados, cache distribuído
        e consistência dos pesos do modelo IA entre workers.
        Expurga ou desconsidera hashes expirados no índice REPLICA_INDEX_KEY.
        """
        local_hash = get_model_sha256()
        cluster_model_hash = local_hash
        replicated_keys: List[str] = sorted(
            {k.split(":yolo=", 1)[0] for k in _LOCAL_REPLICA_STORE.keys()}
        )

        client = self.registry.redis_client
        if client is not None:
            try:
                remote_hash = await client.get(MODEL_HASH_KEY)
                if remote_hash:
                    cluster_model_hash = remote_hash
                members = await client.smembers(REPLICA_INDEX_KEY)
                if members:
                    valid_members: List[str] = []
                    for member in members:
                        exists = (
                            await client.exists(f"{REPLICA_KEY_PREFIX}:{member}")
                            or await client.exists(f"{REPLICA_KEY_PREFIX}:{member}:yolo=1")
                            or await client.exists(f"{REPLICA_KEY_PREFIX}:{member}:yolo=0")
                        )
                        if exists:
                            valid_members.append(member)
                        else:
                            await client.srem(REPLICA_INDEX_KEY, member)
                            _LOCAL_REPLICA_STORE.pop(member, None)
                            _LOCAL_REPLICA_STORE.pop(f"{member}:yolo=1", None)
                            _LOCAL_REPLICA_STORE.pop(f"{member}:yolo=0", None)
                    replicated_keys = sorted(
                        {k.split(":yolo=", 1)[0] for k in _LOCAL_REPLICA_STORE.keys()}
                        | set(valid_members)
                    )
            except Exception:
                pass

        return {
            "node_id": self.registry.node_id,
            "dns_name": self.registry.dns_name,
            "consistency_model": self.consistency_model,
            "secondary_replica_sync": "eventual",
            "replication_strategy": self.replication_strategy,
            "registry_backend": self.registry.registry_backend,
            "model_sha256": local_hash,
            "cluster_model_sha256": cluster_model_hash,
            "model_consistent": (local_hash == cluster_model_hash),
            "total_replicated_modules": len(replicated_keys),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "replicated_keys": replicated_keys,
        }


class LeaderElectionManager:
    """
    Implementa o protocolo de Eleição de Líder distribuída entre os workers ativos
    do LuminaPV (Issue #3). Utiliza concessões (leases) atômicas no Redis:
        SET luminapv:leader <payload> NX EX 8
    com renovação periódica (heartbeat a cada 2-3s) e failover automático
    (detecção e reeleição em 5-10s caso o líder caia).
    Mantém fallback thread/async-safe em memória para testes unitários ou execução standalone.
    """

    def __init__(self, service_registry: WorkerServiceRegistry) -> None:
        self.registry = service_registry
        self.node_id = service_registry.node_id
        self.role: str = "FOLLOWER"
        self.term: int = 1
        self.leader_id: Optional[str] = None
        self.lease_ttl: int = LEADER_LEASE_TTL_SECONDS
        self._held_lease_term: Optional[int] = None
        self._task: Optional[asyncio.Task] = None
        self.elected_at: Optional[str] = None

    async def elect_or_renew(self) -> Dict[str, Any]:
        """
        Avalia o estado da liderança no cluster e concorre/renova o lease de líder.
        """
        client = self.registry.redis_client
        now_ts = asyncio.get_event_loop().time()
        now_iso = datetime.now(timezone.utc).isoformat()

        if client is not None:
            try:
                # 1. Verifica primeiro se já existe um líder com lease válido em LEADER_KEY
                # (não sobrescrever self.term com LEADER_TERM_KEY enquanto o nó detém o lease,
                # pois disputas concorrentes que perderam SET NX podem ter incrementado LEADER_TERM_KEY).
                raw_leader = await client.get(LEADER_KEY)

                if raw_leader:
                    leader_str = (
                        raw_leader.decode("utf-8")
                        if isinstance(raw_leader, (bytes, bytearray))
                        else str(raw_leader)
                    )
                    current_leader_id = None
                    leader_term: Optional[int] = None
                    try:
                        leader_dict = json.loads(leader_str)
                        if isinstance(leader_dict, dict):
                            current_leader_id = leader_dict.get("leader_id")
                            if "term" in leader_dict:
                                leader_term = int(leader_dict["term"])
                        else:
                            current_leader_id = leader_str
                    except Exception:
                        current_leader_id = leader_str

                    self.leader_id = current_leader_id

                    if current_leader_id == self.node_id:
                        expected_term = (
                            self._held_lease_term
                            if self._held_lease_term is not None
                            else (leader_term if leader_term is not None else self.term)
                        )
                        self.term = expected_term
                        # Este nó é o líder: renova o lease no Redis atomicamente via Lua (compare-and-renew)
                        renew_payload = json.dumps({
                            "leader_id": self.node_id,
                            "dns_name": self.registry.dns_name,
                            "endpoint": f"http://{self.registry.dns_name}:{self.registry.port}",
                            "term": expected_term,
                            "renewed_at": now_iso,
                        })
                        renewed_via_lua: Optional[int] = None
                        if hasattr(client, "eval"):
                            try:
                                lua_res = await client.eval(
                                    _LUA_RENEW_LEADER,
                                    1,
                                    LEADER_KEY,
                                    self.node_id,
                                    str(expected_term),
                                    renew_payload,
                                    str(self.lease_ttl),
                                )
                                if isinstance(lua_res, int) and not isinstance(lua_res, bool):
                                    renewed_via_lua = lua_res
                            except NotImplementedError as lua_err:
                                logger.debug(f"[{self.node_id}] Lua leader renew unsupported by client: {lua_err}")
                            except Exception:
                                # Never fall back to unconditional SET on Redis runtime/network errors (prevents split-brain).
                                raise

                        if renewed_via_lua is not None:
                            if renewed_via_lua == 1:
                                self.role = "LEADER"
                                self._held_lease_term = expected_term
                            else:
                                self.role = "FOLLOWER"
                                self._held_lease_term = None
                                winner_raw = await client.get(LEADER_KEY)
                                if winner_raw:
                                    winner_str = (
                                        winner_raw.decode("utf-8")
                                        if isinstance(winner_raw, (bytes, bytearray))
                                        else str(winner_raw)
                                    )
                                    try:
                                        w_dict = json.loads(winner_str)
                                        self.leader_id = w_dict.get("leader_id")
                                        if "term" in w_dict:
                                            self.term = max(self.term, int(w_dict["term"]))
                                    except Exception:
                                        self.leader_id = winner_str
                                else:
                                    self.leader_id = None
                                raw_term = await client.get(LEADER_TERM_KEY)
                                if raw_term:
                                    self.term = max(self.term, int(raw_term))
                        else:
                            await client.set(LEADER_KEY, renew_payload, ex=self.lease_ttl)
                            self.role = "LEADER"
                            self._held_lease_term = expected_term
                    else:
                        # Outro worker detém o lease: manter-se como seguidor e sincronizar termo
                        self.role = "FOLLOWER"
                        self._held_lease_term = None
                        if leader_term is not None:
                            self.term = max(self.term, leader_term)
                        raw_term = await client.get(LEADER_TERM_KEY)
                        if raw_term:
                            self.term = max(self.term, int(raw_term))
                else:
                    # Nenhum líder ativo (primeiro boot ou líder anterior caiu):
                    # Disputa atômica do lease com NX
                    self._held_lease_term = None
                    new_term = int(await client.incr(LEADER_TERM_KEY))
                    self.term = new_term
                    candidate_payload = json.dumps({
                        "leader_id": self.node_id,
                        "dns_name": self.registry.dns_name,
                        "endpoint": f"http://{self.registry.dns_name}:{self.registry.port}",
                        "term": new_term,
                        "elected_at": now_iso,
                    })

                    acquired = await client.set(
                        LEADER_KEY,
                        candidate_payload,
                        nx=True,
                        ex=self.lease_ttl
                    )

                    if acquired:
                        self.role = "LEADER"
                        self.leader_id = self.node_id
                        self._held_lease_term = new_term
                        self.elected_at = now_iso
                        emit_event(
                            logger,
                            "INFO",
                            "LEADER_ELECTED",
                            f"[{self.node_id}] ELEITO LÍDER do cluster LuminaPV! (Termo={self.term}, Lease={self.lease_ttl}s)",
                            service="node2_worker",
                            node_id=self.node_id,
                        )
                    else:
                        self.role = "FOLLOWER"
                        self._held_lease_term = None
                        winner_raw = await client.get(LEADER_KEY)
                        if winner_raw:
                            winner_str = (
                                winner_raw.decode("utf-8")
                                if isinstance(winner_raw, (bytes, bytearray))
                                else str(winner_raw)
                            )
                            try:
                                w_dict = json.loads(winner_str)
                                self.leader_id = w_dict.get("leader_id") if isinstance(w_dict, dict) else winner_str
                                if isinstance(w_dict, dict) and "term" in w_dict:
                                    self.term = max(self.term, int(w_dict["term"]))
                            except Exception:
                                self.leader_id = winner_str
            except Exception as exc:
                logger.debug(f"Redis indisponível na eleição ({exc}); operando em fallback de líder.")
                self._fallback_elect_or_renew(now_ts, now_iso)
        else:
            self._fallback_elect_or_renew(now_ts, now_iso)

        return {
            "node_id": self.node_id,
            "role": self.role,
            "term": self.term,
            "leader_id": self.leader_id,
        }

    def _fallback_elect_or_renew(self, now_ts: float, now_iso: str) -> None:
        expires_at = _LOCAL_LEADER_STATE.get("lease_expires_at", 0.0)
        curr_leader = _LOCAL_LEADER_STATE.get("leader_id")

        if now_ts < expires_at and curr_leader:
            self.leader_id = curr_leader
            self.term = _LOCAL_LEADER_STATE.get("term", 1)
            if curr_leader == self.node_id:
                self.role = "LEADER"
                self._held_lease_term = self.term
                _LOCAL_LEADER_STATE["lease_expires_at"] = now_ts + self.lease_ttl
            else:
                self.role = "FOLLOWER"
                self._held_lease_term = None
        else:
            _LOCAL_LEADER_STATE["term"] = _LOCAL_LEADER_STATE.get("term", 0) + 1
            _LOCAL_LEADER_STATE["leader_id"] = self.node_id
            _LOCAL_LEADER_STATE["lease_expires_at"] = now_ts + self.lease_ttl
            self.role = "LEADER"
            self.leader_id = self.node_id
            self.term = _LOCAL_LEADER_STATE["term"]
            self._held_lease_term = self.term
            self.elected_at = now_iso

    async def step_down(self) -> Dict[str, Any]:
        """
        Renuncia voluntariamente à liderança para permitir simulação de failover e reeleição.
        Usa Lua compare-and-delete (ou comparação exata no fallback) para nunca apagar lease de outro nó.
        """
        was_leader = (self.role == "LEADER")
        step_term = self._held_lease_term if self._held_lease_term is not None else self.term
        client = self.registry.redis_client
        if client is not None:
            try:
                stepped_via_lua: Optional[int] = None
                if hasattr(client, "eval"):
                    try:
                        lua_res = await client.eval(
                            _LUA_STEP_DOWN_LEADER,
                            1,
                            LEADER_KEY,
                            self.node_id,
                            str(step_term),
                        )
                        if isinstance(lua_res, int) and not isinstance(lua_res, bool):
                            stepped_via_lua = lua_res
                    except Exception as lua_err:
                        logger.debug(f"[{self.node_id}] Lua step_down fallback: {lua_err}")

                if stepped_via_lua is None:
                    curr = await client.get(LEADER_KEY)
                    if curr:
                        curr_str = (
                            curr.decode("utf-8")
                            if isinstance(curr, (bytes, bytearray))
                            else str(curr)
                        )
                        curr_leader_id: Optional[str] = None
                        curr_term: Optional[int] = None
                        try:
                            parsed = json.loads(curr_str)
                            if isinstance(parsed, dict):
                                curr_leader_id = parsed.get("leader_id")
                                if "term" in parsed:
                                    curr_term = int(parsed["term"])
                        except Exception:
                            curr_leader_id = curr_str.strip()

                        if curr_leader_id == self.node_id and (curr_term is None or curr_term == step_term):
                            await client.delete(LEADER_KEY)
            except Exception as e:
                logger.warning(f"Erro ao liberar lease no step_down: {e}")

        if _LOCAL_LEADER_STATE.get("leader_id") == self.node_id:
            _LOCAL_LEADER_STATE["leader_id"] = None
            _LOCAL_LEADER_STATE["lease_expires_at"] = 0.0
        self.role = "FOLLOWER"
        self._held_lease_term = None
        if self.leader_id == self.node_id:
            self.leader_id = None
        emit_event(
            logger,
            "WARN" if was_leader else "INFO",
            "LEADER_STEP_DOWN",
            f"[{self.node_id}] Renunciou voluntariamente à liderança.",
            service="node2_worker",
            node_id=self.node_id,
        )
        return {
            "status": "election_triggered",
            "substatus": "stepped_down",
            "node_id": self.node_id,
            "was_leader": was_leader,
            "role": self.role
        }

    async def _election_loop(self) -> None:
        while True:
            try:
                await self.elect_or_renew()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning(f"Erro no ciclo de eleição de '{self.node_id}': {exc}")
            await asyncio.sleep(ELECTION_CHECK_INTERVAL_SECONDS)

    async def start(self) -> None:
        await self.elect_or_renew()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._election_loop())

    async def stop(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        if self.role == "LEADER":
            await self.step_down()


registry = WorkerServiceRegistry()
replicator = DistributedResultReplicator(registry)
election_manager = LeaderElectionManager(registry)
task_consumer = WorkerTaskConsumer(
    node_id=NODE_ID,
    redis_url=REDIS_URL,
    queue_url=QUEUE_URL,
    bucket_name=BUCKET_NAME,
    aws_region=AWS_REGION,
    aws_ingestion_enabled=AWS_INGESTION_ENABLED,
    replicator=replicator,
    election_manager=election_manager,
    service_registry=registry,
)
configure_structured_logging("node2_worker", NODE_ID)
ring_buffer_handler.set_redis_provider(lambda: registry.redis_client)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await registry.start()
    await replicator.sync_model_cache()
    await election_manager.start()
    await task_consumer.start()
    yield
    await task_consumer.stop()
    await asyncio.to_thread(active_learning_collector.shutdown, 3.0)
    await election_manager.stop()
    await registry.stop()


app = FastAPI(
    title="LuminaPV CV Worker (Node 2)",
    description="Microservice for perspective homography, dynamic grid inference, and EL defect inspection.",
    version="1.0.0",
    lifespan=lifespan,
)

def _get_worker_allowed_origins() -> List[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "").strip()
    env = os.getenv("LUMINAPV_ENV", "development").strip().lower()
    if not raw:
        return [
            "https://localhost",
            "https://gateway.luminapv.local",
            "http://gateway.luminapv.local:8080",
            "http://localhost:8080",
        ]
    origins = [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]
    if env in ("production", "prod"):
        origins = [o for o in origins if o != "*"]
    return origins or ["https://gateway.luminapv.local"]


app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_worker_allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def verify_internal_service_token_middleware(request: Request, call_next):
    """
    Enforces X-Internal-Service-Token on worker internal endpoints (/api/v1/*)
    whenever INTERNAL_SERVICE_TOKEN is configured in the environment.
    """
    expected_token = os.getenv("INTERNAL_SERVICE_TOKEN", "").strip()
    if expected_token and request.url.path.startswith("/api/v1/") and request.url.path != "/api/v1/health":
        provided = (request.headers.get("X-Internal-Service-Token") or "").strip()
        if not provided or not hmac.compare_digest(provided, expected_token):
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                content={"detail": "Acesso interno negado: X-Internal-Service-Token ausente ou inválido."},
            )
    return await call_next(request)


@app.middleware("http")
async def worker_correlation_middleware(request: Request, call_next):
    cid = (
        getattr(request.state, "correlation_id", None)
        or sanitize_correlation_id(request.headers.get("X-Correlation-ID"))
        or new_correlation_id()
    )
    request.state.correlation_id = cid
    t0 = time.perf_counter()
    status_code = 500
    response = None
    with correlation_context(correlation_id=cid, service="node2_worker"):
        try:
            response = await call_next(request)
            status_code = response.status_code
        except Exception as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            metrics_collector.record_http_request(500, latency_ms)
            emit_event(
                logger,
                "ERROR",
                "HTTP_500",
                f"[{registry.node_id}] Unhandled error in {request.method} {request.url.path}: {type(exc).__name__}",
                latency_ms=latency_ms,
                correlation_id=cid,
                service="node2_worker",
                node_id=registry.node_id,
            )
            raise
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    metrics_collector.record_http_request(status_code, latency_ms)
    if response is not None:
        response.headers.setdefault("X-Correlation-ID", cid)
    return response


@app.get("/", tags=["Telemetry"])
async def root_info():
    """
    Root discovery endpoint for Node 2 Worker.
    """
    return {
        "service": "node2_worker",
        "node_id": registry.node_id,
        "service_name": registry.service_name,
        "dns_name": registry.dns_name,
        "role": election_manager.role,
        "term": election_manager.term,
        "leader_id": election_manager.leader_id,
        "consistency_model": replicator.consistency_model,
        "name": "LuminaPV Computer Vision Worker",
        "status": "online",
        "endpoints": {
            "health": "/health",
            "registry_node": "/api/v1/registry/node",
            "replicas_stats": "/api/v1/replicas/stats",
            "cluster_election": "POST /api/v1/cluster/election",
            "active_learning_queue": "GET /api/v1/ai/active-learning/queue",
            "process_module": "POST /api/v1/process-module",
            "docs": "/docs"
        }
    }


@app.get("/health", tags=["Telemetry"])
@app.get("/api/v1/health", tags=["Telemetry"])
async def health_check():
    """
    Cloud Run, Docker, and Service Discovery health/readiness probe.
    Exposes leader election state (role, term, leader_id) and replication telemetry.
    """
    meta = await registry.register_heartbeat()
    stats = await replicator.get_replication_stats()
    queue_metrics = await task_consumer.get_queue_metrics()
    return {
        "status": "healthy",
        "service": "node2_worker",
        "version": "1.0.0",
        "node_id": meta["node_id"],
        "service_name": meta["service_name"],
        "dns_name": meta["dns_name"],
        "endpoint": meta["endpoint"],
        "role": election_manager.role,
        "term": election_manager.term,
        "leader_id": election_manager.leader_id,
        "model_sha256": meta["model_sha256"],
        "yolo_defect_threshold": meta["yolo_defect_threshold"],
        "model_consistent": stats["model_consistent"],
        "consistency_model": stats["consistency_model"],
        "replicated_modules_count": stats["total_replicated_modules"],
        "task_consumer": task_consumer.get_stats(),
        "active_learning": active_learning_collector.get_stats(),
        "queue_metrics": queue_metrics,
        "pending_tasks": queue_metrics["pending_tasks"],
        "inflight_tasks": queue_metrics["inflight_tasks"],
        "dlq_count": queue_metrics["dlq_count"],
        "recovered_tasks_count": queue_metrics["recovered_tasks_count"],
        "last_seen": meta["last_seen"],
        "registry_backend": meta["registry_backend"],
    }


@app.post("/api/v1/cluster/election", tags=["Coordination"])
async def trigger_cluster_election(action: Optional[str] = "step_down"):
    """
    Permite simular reeleição de líder entre workers (Issue #3).
    Ações suportadas: 'step_down' (renúncia voluntária) ou 'reelect' (forçar reavaliação).
    """
    if action == "step_down":
        res = await election_manager.step_down()
        return {"status": "election_triggered", "action": "step_down", **res}
    res = await election_manager.elect_or_renew()
    return {"status": "election_evaluated", "action": "reelect", **res}


@app.get("/api/v1/registry/node", tags=["Service Discovery"])
async def get_node_registry_info():
    """
    Retorna os metadados completos de auto-registro e nomeação deste nó worker.
    """
    return await registry.register_heartbeat()


@app.get("/api/v1/replicas/stats", tags=["Replication & Consistency"])
async def get_replicas_stats():
    """
    Retorna estatísticas de replicação de dados, cache distribuído de inferência
    e verificação de consistência do modelo YOLOv8-cls ('best.pt').
    """
    return await replicator.get_replication_stats()


@app.get("/api/v1/replicas/{content_sha256}", tags=["Replication & Consistency"])
async def get_replicated_module(
    content_sha256: str,
    use_yolo: Optional[bool] = Query(default=None),
):
    """
    Recupera um resultado de inspeção replicado a partir do hash SHA-256 da imagem.
    """
    replica = await replicator.get_replica_by_sha256(content_sha256, use_yolo=use_yolo)
    if replica is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Replica with content_sha256 '{content_sha256}' not found."
        )
    return replica


class ActiveLearningReviewRequest(BaseModel):
    sample_id: str
    human_label: str
    reviewed_by: Optional[str] = None


@app.get("/api/v1/ai/active-learning/queue", tags=["AI & Active Learning"])
async def get_active_learning_queue(
    review_status: Optional[str] = Query("pending", description="Filtrar por status: pending, reviewed, approved, curated ou all"),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    include_thumbs: bool = Query(False, description="Quando true, anexa miniatura base64 PNG de cada crop"),
):
    """
    Lista amostras de células isoladas na zona cinzenta (0.50 <= P(defeituosa) <= 0.75)
    para curadoria humana (Human-in-the-Loop / Active Learning) e métricas da fila.
    """
    return await asyncio.to_thread(
        active_learning_collector.get_queue,
        review_status=review_status,
        limit=limit,
        offset=offset,
        flush_pending=True,
        include_thumbs=include_thumbs,
    )


@app.post("/api/v1/ai/active-learning/review", tags=["AI & Active Learning"])
async def review_active_learning_sample(payload: ActiveLearningReviewRequest):
    """
    Registra a curadoria humana ('boa' ou 'defeituosa') para uma amostra da fila Active Learning.
    """
    try:
        updated = await asyncio.to_thread(
            active_learning_collector.review_sample,
            payload.sample_id,
            payload.human_label,
            payload.reviewed_by,
        )
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))

    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Amostra Active Learning '{payload.sample_id}' não encontrada.",
        )
    return {"status": "reviewed", "item": updated}


@app.post(
    "/api/v1/process-module",
    response_model=ModuleResult,
    status_code=status.HTTP_200_OK,
    tags=["Computer Vision"],
    summary="Process a single full-size solar module EL image"
)
async def process_module(
    file: UploadFile = File(...),
    use_yolo: bool = True,
    use_cache: bool = True
):
    """
    Accepts raw module image binary via multipart/form-data.
    Checks distributed inference cache first (Read-Your-Writes consistency);
    if not cached, performs perspective rectification, dynamic grid topology estimation,
    in-memory cell slicing, batch YOLOv8-cls classification, and replicates the result.
    """
    filename = file.filename or "module_scan.png"
    logger.info(
        f"[{registry.node_id}] Received module inspection request for: "
        f"'{filename}' (type: {file.content_type}, use_yolo={use_yolo}, use_cache={use_cache})"
    )

    try:
        image_bytes = await file.read()
    except Exception as e:
        logger.error(f"Failed to read upload stream for '{filename}': {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read image stream: {str(e)}"
        )

    if not image_bytes or len(image_bytes) == 0:
        logger.warning(f"Empty upload received for '{filename}'")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Image file '{filename}' is empty."
        )

    try:
        if use_cache:
            cached = await replicator.get_cached_result(
                image_bytes,
                filename=filename,
                use_yolo=use_yolo
            )
            if cached is not None:
                metrics_collector.record_cache_hit()
                emit_event(
                    logger,
                    "INFO",
                    "MODULE_CACHE_HIT",
                    (
                        f"[{registry.node_id}] Distributed cache HIT for '{filename}' "
                        f"(sha256={cached.content_sha256[:12]}..., originally processed by {cached.processed_by_node})"
                    ),
                    module_id=cached.module_id,
                    service="node2_worker",
                    node_id=registry.node_id,
                )
                await metrics_collector.publish_worker_metrics(registry.redis_client, registry.node_id)
                return cached

        # Run computer vision evaluation pipeline off the event loop so heartbeats & leases remain responsive
        result = await asyncio.to_thread(
            evaluate_module,
            image_bytes,
            filename=filename,
            use_yolo=use_yolo,
            node_id=registry.node_id,
        )
        result = await replicator.replicate_result(result, use_yolo=use_yolo)
        await metrics_collector.publish_worker_metrics(registry.redis_client, registry.node_id)
        logger.info(
            f"[{registry.node_id}] Successfully processed & replicated '{filename}': Grid={result.rows}x{result.cols}, "
            f"TotalCells={result.total_cells}, Defective={result.defective_cells_count}, "
            f"Damage={result.module_damage_percentage}%, Status={result.status}"
        )
        return result
    except ValueError as ve:
        logger.error(f"Image decode or vision processing failed for '{filename}': {ve}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unprocessable image stream for '{filename}': {str(ve)}"
        )
    except Exception as e:
        logger.exception(f"Unexpected error processing module '{filename}': {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal computer vision engine failure: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    ssl_certfile = os.getenv("SSL_CERTFILE") or None
    ssl_keyfile = os.getenv("SSL_KEYFILE") or None
    uvicorn_kwargs: Dict[str, Any] = {"host": "0.0.0.0", "port": WORKER_PORT}
    if ssl_certfile and ssl_keyfile and os.path.isfile(ssl_certfile) and os.path.isfile(ssl_keyfile):
        uvicorn_kwargs["ssl_certfile"] = ssl_certfile
        uvicorn_kwargs["ssl_keyfile"] = ssl_keyfile
    uvicorn.run(app, **uvicorn_kwargs)
