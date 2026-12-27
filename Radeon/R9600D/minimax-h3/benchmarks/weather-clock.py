"""Summarize a fresh v1 weather replay. Run before copying or touching the receipts."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def summarize(work):
    raw = work / 'weather-nine'
    delivery = work / 'weather-delivery'
    report = read(work / 'report.json')
    require(report['checks'] == 'OK', 'Run the v1 validator first')
    run = report['runs']['weather']
    require(run['unique_forwards'] == 72 and len(run['shots']) == 9, 'Expected nine full shots')
    wall = raw / 'wall.json'
    clock = read(wall)
    require(clock['assembled'] is False, 'Expected the pre-assembly timer from v1')
    require(run['wall'] == clock, 'Timer and validation report differ')
    check_end = wall.stat().st_mtime
    first = check_end - clock['first_request_through_last_check_s']
    # The launcher writes the first image immediately before the first submission.
    # A copied tree or clock adjustment can invalidate the time estimate.
    gap = first - (raw / 'long/weather-01/images0.png').stat().st_mtime
    require(abs(gap) <= 1.0, 'Inconsistent file times. Use the original run directory.')
    assembly = read(raw / 'long/assembly.json')
    require(digest(raw / 'long/felt45.mp4') == assembly['sha256'], 'Raw video differs from receipt')
    checks = read(delivery / 'check-delivery.json')
    require(checks['caption_check'] and len(checks['bilingual_pixels']) == 19, 'Caption check failed')
    require(digest(delivery / 'Howard-45s-bilingual.mp4') == checks['sha256'] == report['final']['sha256'],
            'Delivery differs from receipt or validation report')
    caption = read(delivery / 'timing-caption.json')['wall']
    verified = read(delivery / 'timing-verify.json')['wall']
    require(first < check_end <= assembly['start_unix'] <= assembly['end_unix'] <= caption <= verified,
            'Inconsistent timestamps')
    request_sum = sum(item['request_s'] for item in run['shots'])
    require(math.isclose(run['request_sum_s'], request_sum) and request_sum <= check_end - first,
            'Inconsistent requests')
    return {
        'quality': report['quality'],
        'service_start_s': clock['startup_s'],
        'dit_s': run['stage_sums_s']['dit'],
        'request_sum_s': request_sum,
        'first_request_through_last_check_s': clock['first_request_through_last_check_s'],
        'shutdown_and_post_setup_s': assembly['start_unix'] - check_end,
        'mux_and_trim_s': assembly['assembly_s'],
        'estimated_first_request_to_raw_s': assembly['end_unix'] - first,
        'estimated_first_request_to_bilingual_s': caption - first,
        'estimated_first_request_to_verified_s': verified - first,
        'lip_review_s': [[c['begin'], c['end']] for c in checks['lip'] if c['review']],
        'final_sha256': checks['sha256'],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    print(json.dumps(summarize(parser.parse_args().work), indent=2, allow_nan=False))
