Azure Blob Storage
==================

A native L2 adapter that stores KV cache objects in Microsoft Azure Blob
Storage using the async ``azure-storage-blob`` SDK. Unlike ``nixl_store`` with
``backend: "AZURE_BLOB"``, this adapter does not require NIXL and supports
Microsoft Entra ID (Azure Kubernetes Service Workload Identity / Managed
Identity), key listing (``list_l2_keys``), and watermark-triggered L2 eviction.

**Prerequisites:**

Install the Azure Blob Storage Python SDK and ``aiohttp``:

.. code-block:: bash

    pip install azure-storage-blob azure-identity aiohttp

**Required fields:**

- ``container_name`` (string): Target Azure Blob Storage container name.

**Optional fields:**

- ``account_url`` (string): Full storage account URL (e.g.
  ``"https://myaccount.blob.core.windows.net"`` or an Azurite emulator URL).
- ``account_name`` (string): Storage account name; falls back to
  ``AZURE_STORAGE_ACCOUNT_NAME`` when ``account_url`` and
  ``connection_string`` are omitted.
- ``endpoint_suffix`` (string, default ``"blob.core.windows.net"``): Storage
  endpoint suffix for public or sovereign Azure clouds.
- ``prefix`` (string, default ``""``): Optional blob prefix inside the
  container (useful when sharing one container across deployments).
- ``connection_string`` / ``sas_token`` / ``account_key`` (string): Explicit
  credentials. When omitted, the adapter checks ``AZURE_STORAGE_CONNECTION_STRING``,
  ``AZURE_STORAGE_SAS_TOKEN``, and ``AZURE_STORAGE_ACCOUNT_KEY``, and otherwise
  authenticates via ``DefaultAzureCredential`` (for example, Azure Kubernetes
  Service Workload Identity or Managed Identity with
  ``Storage Blob Data Contributor`` RBAC).
- ``max_concurrency`` (int, default ``16``): Maximum concurrent Azure Blob
  requests per adapter.
- ``max_capacity_gb`` (float, default ``0.0``): Aggregate capacity used by
  ``get_usage()``. A value of ``0`` disables aggregate eviction
  (``usage_fraction == -1.0``).

**Object sizes:**

A load succeeds only when the stored blob matches the exact destination buffer
size. A larger blob is aborted before writing past the buffer and a shorter
blob is reported as a miss; the blob itself is left unmodified.

**Configuration examples:**

.. code-block:: bash

    # Azure Kubernetes Service Workload Identity / DefaultAzureCredential
    --l2-adapter '{"type": "azure_blob", "account_name": "myaccount", "container_name": "kv-cache", "prefix": "prod"}'

    # Shared cache pool with capacity-bounded LRU eviction
    --l2-adapter '{
      "type": "azure_blob",
      "account_url": "https://myaccount.blob.core.windows.net",
      "container_name": "kv-cache",
      "shared": true,
      "max_capacity_gb": 500,
      "eviction": {
        "eviction_policy": "LRU",
        "trigger_watermark": 0.85,
        "eviction_ratio": 0.2
      }
    }'
