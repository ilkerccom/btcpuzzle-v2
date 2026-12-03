#!/usr/bin/env bash
# Launcher with the v1 image's path and behaviour: cloud instances and user
# templates start the client with `bash /app/btcpuzzle.sh` (Vast.ai "onstart"),
# and the image's ENTRYPOINT is this script too.
#
# Settings come from the v1 environment variables (PUZZLE, USERTOKEN,
# WORKERNAME, APISHARE, PUBKEY, TELEGRAM_TOKEN, TELEGRAM_CHATID, CUSTOM_RANGE,
# SAVE_KEY, CLOUDSEARCH_MODE) or from arguments, which are passed through.
# v1 started one process per GPU; v2 drives every GPU from one process
# (gpu_mode=separate: one range per GPU, like v1).

# v1 set public DNS servers; some hosts ship a broken resolv.conf.
if [ -w /etc/resolv.conf ] && ! grep -q '^nameserver' /etc/resolv.conf 2>/dev/null; then
    echo "nameserver 8.8.8.8" > /etc/resolv.conf
    echo "nameserver 8.8.4.4" >> /etc/resolv.conf
fi

# Checkpoints, worker.name and WINNER files live here (mount it to keep them).
mkdir -p /data
cd /data || exit 1

export BTCPUZZLE_PLAIN="${BTCPUZZLE_PLAIN:-true}"
exec /usr/local/bin/btcpuzzle "$@"
