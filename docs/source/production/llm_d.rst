llm-d Integration
=================

`llm-d <https://github.com/llm-d/llm-d>`_ is an open-source, Kubernetes-native
stack for distributed LLM inference. Its router selects a vLLM pod for each
request. LMCache adds a KV cache layer behind those pods. Each vLLM pod stores
KV cache in the LMCache server on its node. For a repeated prefix, the pod
reads the KV cache from that server.

No change to llm-d is necessary. The integration uses the released llm-d
router chart, router image and P/D sidecar.

.. contents::
   :local:
   :depth: 2

Architecture
------------

- The **llm-d Router** (the Endpoint Picker, EPP) gives a score to each
  model-server pod for each request and selects one pod. In standalone mode,
  an Envoy sidecar in the EPP pod receives the requests. A Gateway API
  provider is not necessary.
- The **InferencePool** selects the model-server pods by label. It also gives
  the port that the router sends requests to.
- The **model servers** are vLLM Deployments. LMCache connects here. Each pod
  uses the ``lmcache/vllm-openai`` image. Each pod gives the LMCache connector
  config to vLLM with ``--kv-transfer-config``.
- One **LMCache server** runs on each GPU node. All vLLM pods on that node use
  it.

.. code-block:: text

   client -> Envoy (8081) -> EPP selects a pod -> vLLM pod (8000)
                                                      |
                                                      | LMCacheMPConnector (CUDA IPC)
                                                      v
                                           LMCache server on the same node

Tested versions
~~~~~~~~~~~~~~~

The tests for this page used one GPU node and these versions:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Component
     - Version
   * - llm-d router chart ``llm-d-router-standalone``
     - ``v1.0.0``
   * - llm-d P/D sidecar ``llm-d-router-disagg-sidecar``
     - ``v1.0.0``
   * - Gateway API Inference Extension (InferencePool CRD)
     - ``v1.6.2``
   * - LMCache server and vLLM image ``lmcache/vllm-openai``
     - ``v0.5.6``

Prerequisites
-------------

- A Kubernetes cluster with one GPU node or more, and the NVIDIA GPU Operator.
  Two GPUs on one node are necessary for P/D disaggregation. The test with two
  decode pods uses two GPUs. Only its last step needs the two pods on one node.
- ``kubectl`` and Helm 3.8 or later.
- A Hugging Face token, if the model is gated. ``Qwen/Qwen3-0.6B`` is not
  gated. `Create the namespace`_ shows how to give the token to the pods.

Prefix KV reuse
---------------

Create the namespace
~~~~~~~~~~~~~~~~~~~~

The LMCache server, the router and the model servers use one namespace. A pod
can read a ConfigMap only from its own namespace.

.. code-block:: bash

   kubectl create namespace llm-d

For a gated model, put the Hugging Face token into a Secret in this namespace.
The command reads the token from the ``HF_TOKEN`` variable of your shell:

.. code-block:: bash

   kubectl -n llm-d create secret generic llm-d-hf-token \
       --from-literal=HF_TOKEN="$HF_TOKEN"

``decode.yaml`` and ``pd_pods.yaml`` have an ``HF_TOKEN`` entry in comment
marks for each vLLM container. Remove the comment marks before you apply the
file. The tokenizer sidecar of the router chart reads the same Secret by
default. ``tokenizer_router_values.yaml`` sets ``env: []`` to stop this. For a
gated model, remove that line.

Deploy the LMCache server
~~~~~~~~~~~~~~~~~~~~~~~~~

``lmcache_engine.yaml`` has three objects:

- A DaemonSet that runs ``lmcache server`` with ``--isolated-ipc`` on each GPU
  node.
- The ``lmcache-engine`` Service with ``internalTrafficPolicy: Local``. Each
  vLLM pod connects to the server on its own node, because CUDA IPC operates
  only on one node.
- The ``lmcache-engine-connection`` ConfigMap. Its ``kv-transfer-config.json``
  key contains the ``LMCacheMPConnector`` settings. The two other keys are for
  `P/D disaggregation`_.

.. literalinclude:: ../../../examples/llm_d_integration/kubernetes/lmcache_engine.yaml
   :language: yaml
   :caption: lmcache_engine.yaml

Apply the manifest from the root of the LMCache repository. Then wait for the
server:

.. code-block:: bash

   kubectl apply -f examples/llm_d_integration/kubernetes/lmcache_engine.yaml
   kubectl -n llm-d rollout status ds/lmcache-engine
   kubectl -n llm-d logs ds/lmcache-engine | grep "cache server is running"
   # LMCache grpc cache server is running on 0.0.0.0:5555

Make sure that each server pod sees the GPUs of its node. The server opens the
KV cache of vLLM through CUDA IPC. Thus it must see every GPU. It requests no
GPU:

.. code-block:: bash

   for p in $(kubectl -n llm-d get pod \
       -l app.kubernetes.io/instance=lmcache-engine -o name); do
     kubectl -n llm-d exec "$p" -- nvidia-smi -L | wc -l
   done

Each pod prints the GPU count of its node. If a pod prints an NVML error,
remove the comment marks from ``securityContext.privileged`` in the manifest.
Then apply the manifest again.

.. note::
   The ``lmcache.mp.isolated_ipc`` value in the ConfigMap must agree with the
   ``--isolated-ipc`` flag of the server. Refer to the *Isolated IPC* section
   of the :doc:`/mp/deployment` guide. For a cluster without the ``nvidia``
   RuntimeClass, refer to *GPU Operator NRI/CDI* in the same guide.

Install the InferencePool CRD
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The llm-d Router creates an ``InferencePool``. The CRD is in the Gateway API
Inference Extension release that llm-d v1.0.0 uses:

.. code-block:: bash

   kubectl apply -f https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/v1.6.2/v1-manifests.yaml
   kubectl wait --for=condition=Established \
       crd/inferencepools.inference.networking.k8s.io --timeout=60s

Install the llm-d Router
~~~~~~~~~~~~~~~~~~~~~~~~

The router selects the model-server pods by label. It sends requests to the
vLLM port:

.. literalinclude:: ../../../examples/llm_d_integration/kubernetes/router_values.yaml
   :language: yaml
   :caption: router_values.yaml

.. code-block:: bash

   helm install llm-d oci://ghcr.io/llm-d/charts/llm-d-router-standalone \
       --version v1.0.0 --namespace llm-d \
       -f examples/llm_d_integration/kubernetes/router_values.yaml --wait

These values use the default plugins of the chart. The ``prefix-cache-scorer``
is one of them (refer to `Prefix-aware routing with two or more pods`_).

The chart gives the release name to its objects. ``llm-d-epp`` is the router
Deployment and Service. ``llm-d`` is the InferencePool. Port 8081 of the
Service is the Envoy listener for clients.

.. note::
   The chart requests 8 CPUs for the EPP container and 4 CPUs for the Envoy
   container. It requests 8 Gi of memory for each container. For a small
   cluster, set ``router.epp.resources`` and ``router.proxy.resources`` to
   lower values.

   With ``router.inferencePool.create: false``, the chart creates no
   InferencePool. The EPP then selects the pods by label, and the CRD is not
   necessary.

Deploy the decode model server
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The llm-d guides deploy their model servers from kustomize overlays.
``decode.yaml`` has the same structure as their ``decode`` base. It adds the
LMCache settings:

.. literalinclude:: ../../../examples/llm_d_integration/kubernetes/decode.yaml
   :language: yaml
   :caption: decode.yaml

.. code-block:: bash

   kubectl apply -f examples/llm_d_integration/kubernetes/decode.yaml
   kubectl -n llm-d rollout status deploy/decode --timeout=15m

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Setting
     - Reason
   * - ``image: lmcache/vllm-openai``
     - The llm-d overlays use ``vllm/vllm-openai``, which has no LMCache
       client. The client and the server use a versioned protocol. Thus the
       two must have the same image tag.
   * - ``PYTHONHASHSEED=0``
     - The token hashes must be the same in all processes.
   * - ``LMCACHE_KV_CONFIG`` and ``$(LMCACHE_KV_CONFIG)``
     - Kubernetes reads the connector JSON from the ConfigMap when the pod
       starts. It puts the JSON into the vLLM arguments.
   * - ``llm-d.ai/guide: lmcache``
     - ``modelServers.matchLabels`` of the router selects this label.
   * - ``--no-enable-prefix-caching``
     - With the prefix cache of vLLM on, vLLM serves a repeated prompt from
       its own cache. The request then does not go to LMCache. Keep the flag
       for the test. Remove it in production to use the two cache layers.
   * - Memory-backed ``/dev/shm``
     - The 64 Mi default of the container is too small for the vLLM workers.

Do a test
~~~~~~~~~

Send requests to the router, not to the model pod:

.. code-block:: bash

   kubectl -n llm-d port-forward svc/llm-d-epp 8081:8081 &

Send one long prompt two times. The prompt must be longer than one LMCache
chunk (256 tokens by default):

.. code-block:: bash

   PROMPT="$(printf 'Tell me a long story about a brave knight who lived in a faraway kingdom. %.0s' $(seq 1 90))"
   for i in 1 2; do
     curl -s localhost:8081/v1/completions -H 'Content-Type: application/json' \
       -d "{\"model\":\"Qwen/Qwen3-0.6B\",\"prompt\":\"$PROMPT\",\"max_tokens\":16}" \
       | jq -r '.choices[0].text'
   done

The LMCache server log shows the store operation of the first request. It also
shows the retrieve operation of the second request:

.. code-block:: bash

   kubectl -n llm-d logs -l app.kubernetes.io/instance=lmcache-engine --tail=200 \
     | grep -E "Stored|Retrieved"
   # Stored 1280 tokens in 0.003 seconds
   # Retrieved 1280 tokens in 0.002 seconds

A ``Registered KV cache for GPU ID`` line in the same log shows that the
CUDA IPC handshake with vLLM is complete.

Prefix-aware routing with two or more pods
------------------------------------------

The default plugins of the chart include the ``prefix-cache-scorer``. This
scorer compares blocks of tokens. It gives a high score to the pod that got
the same prefix before. The EPP makes two default producers for the scorer: a
``token-producer`` and the ``approx-prefix-cache-producer``. Without a
tokenizer, the ``token-producer`` estimates the tokens from the bytes of the
request. Thus ``router_values.yaml`` gives prefix-aware routing. A change to
the router is not necessary for a second decode pod:

.. code-block:: bash

   kubectl -n llm-d scale deploy/decode --replicas=2
   kubectl -n llm-d rollout status deploy/decode --timeout=15m

Each decode pod requests one GPU.

Send the prompt of `Do a test`_ 8 more times through the router. The
port-forward of that test must be in operation. Then read the request counter
of each decode pod:

.. code-block:: bash

   PROMPT="$(printf 'Tell me a long story about a brave knight who lived in a faraway kingdom. %.0s' $(seq 1 90))"
   for i in $(seq 1 8); do
     curl -s -o /dev/null localhost:8081/v1/completions -H 'Content-Type: application/json' \
       -d "{\"model\":\"Qwen/Qwen3-0.6B\",\"prompt\":\"$PROMPT\",\"max_tokens\":16}"
   done

   OTHER=""
   for p in $(kubectl -n llm-d get pod -l llm-d.ai/guide=lmcache \
       -o jsonpath='{.items[*].metadata.name}'); do
     n=$(kubectl get --raw /api/v1/namespaces/llm-d/pods/$p:8000/proxy/metrics \
       | awk '/^vllm:request_success_total/ {s+=$2} END {print s+0}')
     echo "$p: $n requests"
     if [ "$n" = "0" ]; then OTHER=$p; fi
   done
   # decode-7b58cc687c-5f96g: 10 requests   (2 from "Do a test" and 8 new requests)
   # decode-7b58cc687c-z227l: 0 requests

The first pod got this prompt before. Thus the scorer gives it the high score,
and the router sends all 8 requests to it. The new pod gets no request.

The scorer is approximate. It records the pod that received each prefix. It
has no data about the KV cache in the LMCache server. But two decode pods on
one node use one LMCache server. Thus the new pod can read the prefix that the
first pod stored. To see this, send the same prompt directly to the new pod.
This step needs the two pods on one node, and ``kubectl scale`` does not make
sure of that. The ``NODE`` column of this command shows the node of each pod:

.. code-block:: bash

   kubectl -n llm-d get pod -l llm-d.ai/guide=lmcache -o wide

Start a port-forward to the new pod:

.. code-block:: bash

   kubectl -n llm-d port-forward pod/$OTHER 8001:8000 &

Send the prompt to the new pod. Then read the source of its prompt tokens:

.. code-block:: bash

   curl -s -o /dev/null localhost:8001/v1/completions -H 'Content-Type: application/json' \
     -d "{\"model\":\"Qwen/Qwen3-0.6B\",\"prompt\":\"$PROMPT\",\"max_tokens\":16}"

   # The source of the prompt tokens of the new pod (vLLM counters).
   kubectl get --raw /api/v1/namespaces/llm-d/pods/$OTHER:8000/proxy/metrics \
     | grep '^vllm:prompt_tokens_by_source_total'
   # vllm:prompt_tokens_by_source_total{...,source="local_compute"} 251.0
   # vllm:prompt_tokens_by_source_total{...,source="local_cache_hit"} 0.0
   # vllm:prompt_tokens_by_source_total{...,source="external_kv_transfer"} 1280.0

The new pod read 1280 prompt tokens from the LMCache server
(``external_kv_transfer``). It computed only the last 251 tokens. The server
log shows one more ``Retrieved 1280 tokens`` line.

Real token IDs (optional)
~~~~~~~~~~~~~~~~~~~~~~~~~

The estimate is not the tokenization of the model. It is sufficient for the
default ``approx-prefix-cache-producer``, which compares a request only with
the requests that the router sent before. The tokenizer sidecar adds one
container to the router pod (1 CPU and 2 Gi of memory in the example values)
and one render call for each request. Use it when a plugin must have the
tokens of the model. One example is the ``precise-prefix-cache-producer``,
which compares the tokens of a request with the KV cache events of vLLM. A
second example is a plugin with a threshold in tokens, such as the
``prefix-based-pd-decider``. With the estimate, such a plugin gets an
approximate token count.

To give real token IDs to the scorer, add the tokenizer sidecar of the chart
and connect the ``token-producer`` plugin to it.
``tokenizer_router_values.yaml`` has only these two additions. Give it to Helm
after ``router_values.yaml``. It uses the model name of the decode pods:

.. literalinclude:: ../../../examples/llm_d_integration/kubernetes/tokenizer_router_values.yaml
   :language: yaml
   :caption: tokenizer_router_values.yaml

.. code-block:: bash

   helm upgrade --install llm-d oci://ghcr.io/llm-d/charts/llm-d-router-standalone \
       --version v1.0.0 --namespace llm-d \
       -f examples/llm_d_integration/kubernetes/router_values.yaml \
       -f examples/llm_d_integration/kubernetes/tokenizer_router_values.yaml --wait

The upgrade makes a new router pod. This stops the port-forward of
`Do a test`_. Start that port-forward again. Then send the 8 requests and read
the counters again. One pod gets all 8 requests, as before.

P/D disaggregation
------------------

The llm-d Router can send the prefill and the decode of each request to
different pods. One LMCache server is the KV cache layer of the two pods:

1. The router selects a decode pod and a prefill pod for each request. It
   selects them by the ``llm-d.ai/role`` label.
2. A routing sidecar in the decode pod sends the prompt to the prefill pod
   with ``max_tokens=1``.
3. The prefill pod stores the prefix in LMCache. For a repeated prompt, it
   reads the prefix from LMCache.
4. The sidecar sends the request to the vLLM of the decode pod. That vLLM gets
   the KV cache from the prefill pod through NIXL. Then it generates the
   output.

Refer to :ref:`mp_disaggregated_prefill` for the connector design. This
section uses the namespace and the LMCache server of `Prefix KV reuse`_. Each
vLLM pod requests one GPU.

Remove the first router and its decode pod
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each release of the router chart makes a ConfigMap with the name ``envoy``.
Thus one namespace can contain only one release. The decode pods of the
procedures before this one also use GPUs. If you did those procedures, remove
their router and their decode pods. Keep the LMCache server:

.. code-block:: bash

   helm -n llm-d uninstall llm-d
   kubectl -n llm-d delete -f examples/llm_d_integration/kubernetes/decode.yaml

Install the router with the P/D plugins
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These values agree with the llm-d v1.0.0 ``pd-disaggregation`` guide. This
release creates no InferencePool. Its EPP selects the pods by label.

.. literalinclude:: ../../../examples/llm_d_integration/kubernetes/pd_router_values.yaml
   :language: yaml
   :caption: pd_router_values.yaml

.. code-block:: bash

   helm upgrade --install llm-d-pd oci://ghcr.io/llm-d/charts/llm-d-router-standalone \
       --version v1.0.0 --namespace llm-d \
       -f examples/llm_d_integration/kubernetes/pd_router_values.yaml --wait

Deploy the prefill and decode pods
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each pod reads the config of its role from the connection ConfigMap. Each
config is a ``MultiConnector`` with ``NixlConnector`` first and
``LMCacheMPConnector`` second. The decode pod also runs the llm-d routing
sidecar. The sidecar listens on port 8000 and sends requests to vLLM on port
8200.

.. literalinclude:: ../../../examples/llm_d_integration/kubernetes/pd_pods.yaml
   :language: yaml
   :caption: pd_pods.yaml

.. code-block:: bash

   kubectl apply -f examples/llm_d_integration/kubernetes/pd_pods.yaml
   kubectl -n llm-d rollout status deploy/prefill --timeout=20m
   kubectl -n llm-d rollout status deploy/decode-pd --timeout=20m

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Setting
     - Reason
   * - ``--disable-hybrid-kv-cache-manager``
     - It is necessary for ``LMCacheMPConnector`` in this configuration. The
       llm-d guide does not set it, because its pods use only
       ``NixlConnector``.
   * - ``VLLM_NIXL_SIDE_CHANNEL_HOST``
     - The NIXL side channel must listen on the pod IP, not on localhost.
   * - ``--no-enable-prefix-caching`` on prefill only
     - A repeated prompt goes to LMCache. Thus the server log shows the
       retrieve operation. Remove the flag in production to use the two cache
       layers.
   * - ``VLLM_HTTP_TIMEOUT_KEEP_ALIVE=120``
     - The sidecar keeps idle connections for 90 s. A shorter keep-alive time
       of vLLM causes connection resets.
   * - ``--enable-prompt-tokens-details`` on decode
     - The response then shows ``cached_tokens``.
   * - ``kv_role: kv_both`` for the ``LMCacheMPConnector`` of the decode pod
     - The operator gives this role to the two pods. In this procedure, the
       prefill pod stores the prompt, and the decode pod gets its KV cache
       through NIXL. The connector stores only the chunks that are not in the
       server. Thus the decode pod stores no chunk. With the
       ``prefix-based-pd-decider`` of llm-d, some requests go only to the
       decode pod. The decode pod then stores the prompt.

Do a P/D test
~~~~~~~~~~~~~

Send one long prompt two times through the P/D router:

.. code-block:: bash

   kubectl -n llm-d port-forward svc/llm-d-pd-epp 8082:8081 &
   PROMPT="$(printf 'Tell me a long story about a brave knight who lived in a faraway kingdom. %.0s' $(seq 1 90))"
   for i in 1 2; do
     curl -s localhost:8082/v1/completions -H 'Content-Type: application/json' \
       -d "{\"model\":\"Qwen/Qwen3-0.6B\",\"prompt\":\"$PROMPT\",\"max_tokens\":16}" \
       | jq '.usage.prompt_tokens_details.cached_tokens'
   done
   # 0       first request
   # 1280    second request (the number changes with the prompt length)

Then examine each part of the path:

.. code-block:: bash

   # The decode pod got the KV cache through NIXL.
   kubectl -n llm-d logs deploy/decode-pd -c modelserver \
     | grep "NIXL compatibility check passed"

   # The prefill pod stored the prefix. Then it read the prefix for the second request.
   kubectl -n llm-d logs -l app.kubernetes.io/instance=lmcache-engine --tail=200 \
     | grep -E "Stored|Retrieved"
   # Stored 1280 tokens in 0.004 seconds
   # Retrieved 1280 tokens in 0.001 seconds

   # Each pod served the two requests (vLLM request counters).
   for r in prefill:8000 decode:8200; do
     p=$(kubectl -n llm-d get pod \
         -l llm-d.ai/guide=lmcache-pd,llm-d.ai/role=${r%%:*} \
         -o jsonpath='{.items[0].metadata.name}')
     echo "${r%%:*}: $(kubectl get --raw \
         /api/v1/namespaces/llm-d/pods/$p:${r##*:}/proxy/metrics \
       | awk '/^vllm:request_success_total/ {s+=$2} END {print s}') requests"
   done
   # prefill: 2 requests
   # decode: 2 requests

Use the LMCache Operator
------------------------

.. warning::

   The LMCache Kubernetes operator (``operator/``) is deprecated and no
   longer maintained. It is expected to be removed from this repository in
   2027Q1. Existing release artifacts (e.g. ``operator-v*`` ``install.yaml``)
   will not receive fixes or updates.
   Prefer the manual manifests above for new deployments.

The :doc:`LMCache Operator </mp/operator>` creates the same DaemonSet, Service
and ConfigMap from an ``LMCacheEngine`` resource. The ConfigMap name is
``<engine-name>-connection``. With ``spec.pd``, the ConfigMap also has the
prefiller and decoder keys. Use that ConfigMap name in ``decode.yaml`` and
``pd_pods.yaml``.

The injection webhook of the operator does not change a container that sets
``command``. The llm-d model-server overlays set
``command: ["vllm", "serve"]``. Thus this page sets the connector config in
the Deployment. The tests of `Prefix KV reuse`_ and `P/D disaggregation`_ used
an LMCache server as in ``lmcache_engine.yaml``.

Troubleshooting
---------------

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Symptom
     - Cause
     - Fix
   * - ``curl`` to the router returns 503 immediately after the install.
     - No model-server pod is Ready.
     - Wait until the decode Deployment is Ready.
   * - 503 continues, and the EPP log shows no endpoints.
     - ``modelServers.matchLabels`` does not agree with the pod labels, or
       ``targetPorts`` is not the vLLM port.
     - Use the same ``llm-d.ai/guide`` value on the two sides. Set
       ``targetPorts`` to the vLLM port.
   * - ``no matches for kind "InferencePool"`` during the Helm install.
     - The InferencePool CRD is not installed.
     - Install the CRD, or set ``router.inferencePool.create=false``.
   * - ``ConfigMap "envoy" ... exists and cannot be imported into the current
       release`` during the Helm install.
     - A different release of the router chart is in the namespace.
     - Uninstall that release (refer to
       `Remove the first router and its decode pod`_).
   * - vLLM stops at ``Registering kv caches`` and starts again. The LMCache
       server log shows ``Device UUID ... not found in the discovered
       devices``.
     - The LMCache server pod does not see the GPUs of the node.
     - Set ``securityContext.privileged`` for the server (refer to
       `Deploy the LMCache server`_).
   * - The LMCache server log shows no ``Stored`` line.
     - The prompt is shorter than one chunk, or the log is from the server of
       a different node.
     - Use a longer prompt. Read the log of the server on the node of the
       vLLM pod.

Cleanup
-------

Delete the model servers and the router release that are in the namespace.
Then delete the LMCache server and the namespace:

.. code-block:: bash

   kubectl -n llm-d delete --ignore-not-found \
       -f examples/llm_d_integration/kubernetes/pd_pods.yaml \
       -f examples/llm_d_integration/kubernetes/decode.yaml
   for r in llm-d-pd llm-d; do
     if helm -n llm-d status "$r" >/dev/null 2>&1; then
       helm -n llm-d uninstall "$r"
     fi
   done
   kubectl delete -f examples/llm_d_integration/kubernetes/lmcache_engine.yaml
   kubectl delete namespace llm-d
