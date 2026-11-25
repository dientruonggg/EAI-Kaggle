#!/usr/bin/env python3
"""Read-only terminal dashboard for the EAI training queue."""
import argparse
from datetime import datetime, timedelta
import json
import os
import select
import shlex
from statistics import median
import subprocess
import sys
import termios
import time
import tty

try:
    from rich.console import Console, Group
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
except ImportError:
    raise SystemExit('Cần Rich. Cài bằng: python -m pip install rich') from None

RUN = '~/eai-gpu-owner-20261121/long-20261121-205123'
MODELS = {'bbox': 'MobileNetV2 0.5 bbox', 'fomo': 'FOMO 98k'}
STYLES = {
    'running': ('ĐANG CHẠY', 'bold green'),
    'queued': ('ĐANG CHỜ', 'yellow'),
    'complete': ('ĐÃ XONG', 'bold cyan'),
    'failed': ('LỖI', 'bold red'),
    'interrupted': ('GIÁN ĐOẠN', 'bold red'),
    'not_started': ('CHƯA CHẠY', 'dim'),
}
PROBE = """
import json
from pathlib import Path
from statistics import median
import sys

def read(name):
    return json.loads(name.read_text()) if name.is_file() else None

def tail(name):
    if not name.is_file():
        return []
    with name.open('rb') as log:
        log.seek(max(0, name.stat().st_size - 16384))
        return log.read().decode('utf-8', errors='replace').splitlines()[-80:]

run = Path(sys.argv[1]).expanduser()
if not run.is_dir():
    sys.exit('Không tìm thấy thư mục job')
pid = int((run/'queue.pid').read_text())
try:
    active = b'queue.sh' in (Path('/proc')/str(pid)/'cmdline').read_bytes()
except FileNotFoundError:
    active = False
history = read(run.parent/'sweep/results/fomo/0.0008/trial.json')
estimate = median(e['seconds'] + e['dev_seconds'] for e in history['epochs'][-3:]) if history else None
models = {}
for model in ('bbox', 'fomo'):
    models[model] = {
        'progress': read(run/model/'progress.json'),
        'log': tail(run/(model + '.log')),
    }
print(json.dumps(dict(pid=pid, active=active, queue=tail(run/'queue.log'),
                      fomo_seconds=estimate, models=models)))
"""


def poll(args):
    remote = 'python3 -c ' + shlex.quote(PROBE) + ' ' + shlex.quote(args.run)
    try:
        result = subprocess.run(
            ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=4', '--', args.host, remote],
            capture_output=True, text=True, timeout=8, check=True,
        )
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        raise RuntimeError('SSH quá 8 giây') from None
    except subprocess.CalledProcessError as error:
        raise RuntimeError(clean(error.stderr.strip())[-350:] or f'SSH thoát mã {error.returncode}') from None


def clean(line):
    return ''.join(c if c.isprintable() else ' ' for c in line)


def window(progress):
    """Seconds per epoch, and remaining time without improvements / at cap."""
    epochs = progress.get('epochs', [])
    if not epochs:
        return None
    pace = median(e['seconds'] for e in epochs[-10:])
    remaining = max(0, progress['epochs_limit'] - len(epochs))
    patience_left = min(remaining, max(0, progress['patience'] - epochs[-1]['stale']))
    return pace, patience_left * pace, remaining * pace


def clock(base, seconds):
    end = base + timedelta(seconds=seconds)
    return end.strftime('%H:%M') if end.date() == base.date() else end.strftime('%d/%m %H:%M')


def sparkline(epochs):
    values = [e['score'] for e in epochs[-24:]]
    if not values:
        return '—'
    lo, hi = min(values), max(values)
    bars = '▁▂▃▄▅▆▇█'
    return ''.join(bars[round(7 * (v - lo) / (hi - lo))] if hi > lo else '▄' for v in values)


def draw(snapshot, selected, now, error, width, height, live):
    title = Text('EAI  /  V100 TRAINING', style='bold bright_cyan')
    if not snapshot:
        return Panel(Text(error or 'Đang đọc trạng thái qua SSH…'), title=title, border_style='bright_cyan')

    models = snapshot['models']
    cards = []
    side_by_side = width >= 96
    compact = live and not side_by_side and height < 31
    running = next((m for m, v in models.items() if (v['progress'] or {}).get('status') == 'running'), None)
    for model_id, label in MODELS.items():
        record = models[model_id]['progress'] or {}
        status = record.get('status', 'queued' if snapshot['active'] else 'not_started')
        if status == 'running' and not snapshot['active']:
            status = 'interrupted'
        badge, color = STYLES.get(status, (status, 'white'))
        epochs = record.get('epochs', [])
        last = epochs[-1] if epochs else {}
        best, base = record.get('best_metric'), record.get('dev_baseline', {}).get(record.get('metric'))
        limit, patience = record.get('epochs_limit', 400), record.get('patience', 25)
        filled = int(16 * len(epochs) / limit)
        progress = Text('━' * filled + '─' * (16 - filled), style='bright_cyan')
        progress.append(f'  {len(epochs)}/{limit} epoch', style='bold')
        details = Table.grid(padding=(0, 1))
        details.add_column(style='dim')
        details.add_column()
        metric_name = 'mAP50 dev' if model_id == 'bbox' else 'F1 tâm dev'
        if best is not None:
            current = last.get('score', best)
            details.add_row(metric_name, Text(f'{current:.2%}   best {best:.2%} @ {record["best_epoch"]}', 'bold cyan'))
            if not compact and base is not None:
                details.add_row('So lúc bắt đầu', f'{(best - base) * 100:+.2f} điểm %')
        if last:
            details.add_row('Patience  ·  LR', f'{last["stale"]}/{patience}   ·   {last["lr"]:.3g}')
            if not compact:
                details.add_row('24 epoch gần nhất', Text(sparkline(epochs), 'bright_green'))
        timing = window(record)
        if status == 'running' and timing:
            pace, earliest, cap = timing
            details.add_row('Tốc độ', f'{pace:.1f} giây/epoch')
            details.add_row('Dừng nếu hết patience', '≈ ' + clock(now, earliest))
            details.add_row(f'Nếu đủ {limit} epoch', '≈ ' + clock(now, cap))
        elif status == 'queued' and model_id == 'fomo' and snapshot.get('fomo_seconds'):
            pace = snapshot['fomo_seconds']
            details.add_row('Tốc độ sweep trước', f'≈ {pace:.1f} giây/epoch')
            bbox_timing = window(models['bbox']['progress'] or {})
            if bbox_timing:
                _, earliest, cap = bbox_timing
                details.add_row('Bắt đầu sau bbox', f'{clock(now, earliest)}–{clock(now, cap)}')
                details.add_row('Cả hàng đợi xong', f'≈ {clock(now, earliest + patience * pace)}–{clock(now, cap + limit * pace)}')
        elif status == 'complete':
            reason = 'hết patience' if record['stop_reason'] == 'early_stopping' else 'đủ số epoch'
            details.add_row('Kết thúc', reason)
        elif status == 'failed':
            details.add_row('Lỗi', Text(clean(record.get('error', ''))))
        cards.append(Panel(Group(Text(badge, style=color), progress, details),
                           title=label, title_align='left', border_style='cyan' if status == 'running' else 'blue'))

    layout = Table.grid(expand=True, padding=(0, 1) if side_by_side else 0)
    layout.add_column(ratio=1)
    if side_by_side:
        layout.add_column(ratio=1)
        layout.add_row(*cards)
    else:
        for card in cards:
            layout.add_row(card)

    log_model = selected or running or ('fomo' if models['fomo']['log'] else 'bbox')
    log = models[log_model]['log']
    log_title = f'Log · {log_model}' if log else 'Log · hàng đợi'
    lines = max(1, min(15, height - (19 if side_by_side else 23 if compact else 28))) if live else 6
    output = Text()
    for index, line in enumerate((log or snapshot['queue'])[-lines:]):
        color = 'bright_cyan' if line.startswith('EPOCH') else 'dim'
        if 'Traceback' in line or line.startswith('EXIT') and ' 0 ' not in line:
            color = 'bright_red'
        if index:
            output.append('\n')
        output.append(clean(line), style=color)
    footer = Text(f'PID {snapshot["pid"]}  ·  {now:%d/%m %H:%M:%S %Z}', 'dim')
    if live:
        footer.append('   1 bbox   2 FOMO   0 tự chọn   r tải lại   q thoát', 'cyan')
    if error:
        footer.append(f'\nMất cập nhật · {error}', 'bold red')
    return Panel(Group(layout, Panel(output, title=log_title, border_style='blue'), footer),
                 title=title, border_style='bright_cyan')


def watch(args, console):
    fd = sys.stdin.fileno()
    terminal = termios.tcgetattr(fd)
    snapshot = selected = error = None
    observed = datetime.now().astimezone()
    deadline = 0
    try:
        tty.setcbreak(fd)
        with Live(console=console, screen=True, auto_refresh=False, vertical_overflow='crop') as display:
            while True:
                if time.monotonic() >= deadline:
                    try:
                        snapshot = poll(args)
                        observed = datetime.now().astimezone()
                        error = None
                    except (OSError, RuntimeError, ValueError) as exc:
                        error = clean(str(exc))
                    deadline = time.monotonic() + args.interval
                display.update(draw(snapshot, selected, observed, error, console.width, console.height, True), refresh=True)
                if select.select([fd], [], [], max(0, deadline - time.monotonic()))[0]:
                    key = os.read(fd, 1)
                    if key in (b'q', b''):
                        return
                    if key in (b'0', b'1', b'2'):
                        selected = {b'0': None, b'1': 'bbox', b'2': 'fomo'}[key]
                    if key == b'r':
                        deadline = 0
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, terminal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', required=True, help='SSH host or alias')
    parser.add_argument('--run', default=RUN)
    parser.add_argument('--interval', default=5.0, type=float)
    parser.add_argument('--once', action='store_true', help='in một snapshot rồi thoát')
    args = parser.parse_args()
    if not 1 <= args.interval <= 60:
        parser.error('--interval phải trong khoảng 1–60 giây')
    console = Console(highlight=False)
    if args.once or not (console.is_terminal and sys.stdin.isatty()):
        try:
            data = poll(args)
        except (OSError, RuntimeError, ValueError) as exc:
            parser.exit(1, f'{clean(str(exc))}\n')
        console.print(draw(data, None, datetime.now().astimezone(), None, console.width, console.height, False))
    else:
        try:
            watch(args, console)
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
