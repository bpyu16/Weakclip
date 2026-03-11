#!/usr/bin/env bash

CONFIG=$1
PORT=${PORT:-29504}

PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
python3 -m torch.distributed.launch --nproc_per_node=1 --master_port=$PORT \
    $(dirname "$0")/train.py $CONFIG --launcher pytorch ${@:2}
