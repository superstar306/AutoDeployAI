"""Kubernetes client wrapper for deployment and rollback operations."""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

try:
    from kubernetes import client as k8s_client, config as k8s_config
    from kubernetes.client.exceptions import ApiException
    K8S_AVAILABLE = True
except ImportError:
    K8S_AVAILABLE = False


class KubernetesClient:
    def __init__(self, in_cluster: bool = True, kubeconfig: str | None = None) -> None:
        if not K8S_AVAILABLE:
            raise ImportError("kubernetes package not installed")
        if in_cluster:
            k8s_config.load_incluster_config()
        else:
            k8s_config.load_kube_config(config_file=kubeconfig)
        self._apps_v1 = k8s_client.AppsV1Api()
        self._core_v1 = k8s_client.CoreV1Api()

    def patch_deployment_image(self, namespace: str, name: str, image: str) -> None:
        body = {"spec": {"template": {"spec": {"containers": [{"name": name, "image": image}]}}}}
        self._apps_v1.patch_namespaced_deployment(name=name, namespace=namespace, body=body)
        logger.info("Deployment image patched", extra={"name": name, "image": image})

    def is_deployment_ready(self, namespace: str, name: str) -> bool:
        deployment = self._apps_v1.read_namespaced_deployment(name=name, namespace=namespace)
        desired = deployment.spec.replicas or 1
        ready = deployment.status.ready_replicas or 0
        return ready >= desired

    def scale_deployment(self, namespace: str, name: str, replicas: int) -> None:
        body = {"spec": {"replicas": replicas}}
        self._apps_v1.patch_namespaced_deployment_scale(name=name, namespace=namespace, body=body)
        logger.info("Deployment scaled", extra={"name": name, "replicas": replicas})

    def get_deployment_replicas(self, namespace: str, name: str) -> int:
        deployment = self._apps_v1.read_namespaced_deployment(name=name, namespace=namespace)
        return deployment.spec.replicas or 0

    def list_deployments(self, namespace: str) -> list[dict[str, Any]]:
        deployments = self._apps_v1.list_namespaced_deployment(namespace=namespace)
        return [
            {
                "name": d.metadata.name,
                "image": d.spec.template.spec.containers[0].image,
                "replicas": d.spec.replicas,
                "ready": d.status.ready_replicas or 0,
            }
            for d in deployments.items
        ]

    def get_pod_logs(self, namespace: str, pod_name: str, tail_lines: int = 100) -> str:
        try:
            return self._core_v1.read_namespaced_pod_log(
                name=pod_name, namespace=namespace, tail_lines=tail_lines
            )
        except ApiException as exc:
            logger.error("Failed to fetch pod logs", extra={"pod": pod_name, "error": str(exc)})
            return ""
