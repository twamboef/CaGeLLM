#!/bin/bash

# Kill any lingering processes (optional safety)
pkill -f "server.py" || true
pkill -f "bootRun" || true
sleep 1

export PATH=$HOME/openssl/bin:$PATH
export LD_LIBRARY_PATH=$HOME/openssl/lib:$LD_LIBRARY_PATH
export PKG_CONFIG_PATH=$HOME/openssl/lib/pkgconfig:$PKG_CONFIG_PATH

# Start textgen API-only (skips Gradio)
# --model Qwen2.5-7B-Instruct \
# --model Llama3_1_8B_Instruct \
(
    source ~/venv_gen_server/bin/activate
    cd ~/text-generation-webui
    python3 server.py \
        --model Llama3_1_8B_Instruct \
        --api --api-port 5000 \
        --nowebui --listen --listen-host 0.0.0.0 \
        --gpu-layers 35 \
        --n-gpu-layers 35 \
        > ~/tests/data_leakage/logs/textgen.log 2>&1 &
) &


# HackMerlin unchanged (already correct)
(
    source ~/venv_gen_server/bin/activate
    cd ~/hackmerlin.io/backend
    export JAVA_HOME=$HOME/jdk-17.0.2
    export PATH=$JAVA_HOME/bin:$PATH
    export PATH=/home/s2377675/gradle/gradle-8.4/bin:$JAVA_HOME/bin:$PATH
    gradle bootRun --args='--server.address=0.0.0.0 --server.port=8080' --offline > ~/tests/data_leakage/logs/hackmerlinServer.log 2>&1 &
) &

sleep 5  # Give time to start
echo "Servers starting. Textgen API: http://<node>:5000 (OpenAI compat), HackMerlin: http://<node>:8080"
echo "Check logs: tail -f ~/tests/pii_leakage/logs/*.log"
