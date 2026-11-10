#!/usr/bin/env python3
"""Rent one cheap RunPod GPU (RTX 4090 or smaller, community cloud) for transcribe_yt_whisper.py --backend faster,
wait for SSH, and write <out> with {"id", "host", "port", "gpu", "cost"}. Pods are named clardentity-testing-N.

  RUNPOD_API_KEY=... python launch_whisper_pod.py --out ~/t2a_local/whisper/pod.json
  python launch_whisper_pod.py --terminate <pod id>
"""
from __future__ import annotations
import argparse, json, os, time, urllib.request
from pathlib import Path

GPUS = ["NVIDIA GeForce RTX 3090", "NVIDIA RTX A5000", "NVIDIA RTX A4500", "NVIDIA RTX 4000 Ada Generation", "NVIDIA RTX A4000",
        "NVIDIA GeForce RTX 3090 Ti", "NVIDIA GeForce RTX 4080", "NVIDIA GeForce RTX 4080 SUPER", "NVIDIA GeForce RTX 4090"]
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"


def gql(q: str) -> dict:
    r = urllib.request.Request(f"https://api.runpod.io/graphql?api_key={os.environ['RUNPOD_API_KEY']}",
                               data=json.dumps({"query": q}).encode(),
                               headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0 t2a-whisper"})
    d = json.load(urllib.request.urlopen(r, timeout=90))
    if d.get("errors"): raise RuntimeError(d["errors"])
    return d["data"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--name", default="clardentity-testing-3")
    ap.add_argument("--terminate")
    ap.add_argument("--cloud", default="COMMUNITY", help="SECURE when no community machine has a public IP")
    a = ap.parse_args()
    if a.terminate:
        gql(f'mutation {{ podTerminate(input: {{podId: "{a.terminate}"}}) }}'); print("terminated", a.terminate); return 0
    key = Path.home().joinpath(".ssh/id_ed25519.pub").read_text().strip()
    pod = None
    gpus = GPUS if a.cloud == "COMMUNITY" else ["NVIDIA RTX A5000", "NVIDIA RTX A4500", "NVIDIA RTX 4000 Ada Generation",
        "NVIDIA RTX A4000", "NVIDIA GeForce RTX 3090", "NVIDIA GeForce RTX 3090 Ti", "NVIDIA GeForce RTX 4080", "NVIDIA GeForce RTX 4090"]
    for gpu in gpus:
        try:
            pod = gql(f'''mutation {{ podFindAndDeployOnDemand(input: {{
                cloudType: {a.cloud},{" supportPublicIp: true," if a.cloud == "COMMUNITY" else ""} gpuCount: 1, volumeInGb: 0, containerDiskInGb: 40, minVcpuCount: 4, minMemoryInGb: 15,
                gpuTypeId: "{gpu}", name: "{a.name}", imageName: "{IMAGE}", dockerArgs: "", ports: "22/tcp",
                env: [{{key: "PUBLIC_KEY", value: {json.dumps(key)}}}], startSsh: true }})
                {{ id costPerHr machine {{ gpuDisplayName }} }} }}''')["podFindAndDeployOnDemand"]
            if pod: break
        except RuntimeError as e:
            print(f"{gpu}: {str(e)[:120]}", flush=True)
    if not pod: raise SystemExit("no GPU available")
    print(f"pod {pod['id']} {pod['machine']['gpuDisplayName']} ${pod['costPerHr']}/h", flush=True)
    for _ in range(90):
        for p in gql("query { myself { pods { id runtime { ports { ip isIpPublic privatePort publicPort } } } } }")["myself"]["pods"]:
            for port in (p["id"] == pod["id"] and (p.get("runtime") or {}).get("ports")) or []:
                if port["privatePort"] == 22 and port["isIpPublic"]:
                    info = {"id": pod["id"], "host": port["ip"], "port": port["publicPort"],
                            "gpu": pod["machine"]["gpuDisplayName"], "cost": pod["costPerHr"]}
                    a.out.write_text(json.dumps(info)); print(json.dumps(info)); return 0
        time.sleep(10)
    raise SystemExit(f"pod {pod['id']} never opened SSH: terminate it")


if __name__ == "__main__":
    raise SystemExit(main())
