"""Classify AMDGPU kernel records for the case runner and RCCL preflight."""
import fcntl
import re


FAULT = re.compile(
    r'MES INV_TLBS pre-recovery|MES.*(?:failed|timeout|timed\s+out)|GPU reset|GPU recovery|'
    r'SurpriseDown|uncorrect(?:able|ed) error|ring .*(?:timeout|timed\s+out)|VM_L2_PROTECTION_FAULT',
    re.I,
)
# Only the exact success record emitted by the tested pipe 1 patch is nonfatal.
SUCCESS = re.compile(
    r'\bamdgpu [0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]: MES INV_TLBS pre-recovery '
    r'pipe=1 seq=[0-9]+ wb=[0-9]+ pasid=[0-9]+ fw_hub=[0-9]+ '
    r'fence_wait_ret=[1-9][0-9]* first=0x0000000000000000 last=0x0000000000000001 '
    r'polls=(?:[1-9]|[1-4][0-9]|50)\Z'
)


def hardware_faults(kernel, folder):
    faults = []
    retries = {}
    for line in kernel.splitlines():
        if not FAULT.search(line):
            continue
        match = SUCCESS.search(line)
        if match is None or FAULT.search(line[:match.start()]):
            faults.append(line)
        else:
            retries[match.group()] = line

    if retries:
        # Each poll resamples the same dmesg window. Keep one raw line per request.
        with (folder / 'mes-retries.log').open('a+') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.seek(0)
            for line in stream:
                match = SUCCESS.search(line.rstrip('\n'))
                if match:
                    retries.pop(match.group(), None)
            for line in retries.values():
                stream.write(line + '\n')
            stream.flush()
    return faults
