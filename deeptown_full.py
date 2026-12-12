import math
import time
import random
import numpy as np
import pygame
import sounddevice as sd

# --- ГЛОБАЛЬНЫЕ НАСТРОЙКИ ДИП-ПРОГРАММЫ (NeuroDive v1.1.0) ---
SAMPLE_RATE = 44100
BASE_FREQ = 160.0          # Глубокий несущий тон (Гц)
START_BEAT_FREQ = 14.0     # Начальная частота бинаурального ритма (Beta)
END_BEAT_FREQ = 6.5        # Целевая частота глубокого погружения (Theta)
RAMP_DURATION_SEC = 300.0  # Время спуска частот (5 минут = 300 секунд)
SESSION_MINUTES = 15       # Таймер принудительного выброса (в минутах)
MIC_SENSITIVITY = 45.0     # Начальная чувствительность микрофона (стрелки ВВЕРХ/ВНИЗ)

# Состояние био-отклика и аудиосинтеза
breath_level = 0.0
current_beat_freq = START_BEAT_FREQ
audio_active = True
audio_samples_played = 0

phase_l = 0.0
phase_r = 0.0
phase_sub_l = 0.0
phase_sub_r = 0.0
phase_breath = 0.0

pink_buffer = None
pink_len = 0
pink_idx = 0


def audio_in_callback(indata, frames, time_info, status):
    """Считывает уровень дыхания/звука с микрофона в реальном времени."""
    global breath_level, MIC_SENSITIVITY
    if len(indata) == 0:
        return
    rms = np.linalg.norm(indata) / np.sqrt(len(indata))
    target = min(1.0, float(rms) * MIC_SENSITIVITY)
    breath_level = breath_level * 0.85 + target * 0.15


def generate_pink_noise(samples):
    """Генерирует мягкий розовый шум (эффект информационного кокона)."""
    uneven = samples % 2
    X = np.random.randn(samples // 2 + 1 + uneven) + 1j * np.random.randn(samples // 2 + 1 + uneven)
    S = np.sqrt(np.arange(len(X)) + 1.0)
    y = (np.fft.irfft(X / S)).real
    if uneven:
        y = y[:-1]
    peak = np.max(np.abs(y))
    return y / peak if peak > 0 else y


def generate_seamless_pink_noise(duration_sec=20):
    """Создает бесшовно зацикленный буфер розового шума."""
    samples = int(SAMPLE_RATE * duration_sec)
    fade = int(SAMPLE_RATE * 0.5)
    raw = generate_pink_noise(samples + fade)
    head = raw[:samples].copy()
    tail = raw[samples:]
    alpha = np.linspace(0.0, 1.0, fade)
    w_in = np.sin(alpha * math.pi * 0.5)
    w_out = np.cos(alpha * math.pi * 0.5)
    head[:fade] = head[:fade] * w_in + tail * w_out
    return head.astype(np.float64)


def audio_out_callback(outdata, frames, time_info, status):
    """Генерирует бинауральный звук с плавным спуском частоты (14.0 -> 6.5 Гц) в реальном времени."""
    global phase_l, phase_r, phase_sub_l, phase_sub_r, phase_breath
    global pink_idx, audio_samples_played, current_beat_freq

    if not audio_active or pink_buffer is None:
        outdata.fill(0.0)
        return

    t_block = (audio_samples_played + np.arange(frames, dtype=np.float64)) / SAMPLE_RATE
    audio_samples_played += frames

    # Прогрессивный спуск частоты: 14.0 Гц -> 6.5 Гц за первые 5 минут
    progress = np.clip(t_block / RAMP_DURATION_SEC, 0.0, 1.0)
    beat_freqs = START_BEAT_FREQ - (START_BEAT_FREQ - END_BEAT_FREQ) * progress
    current_beat_freq = float(beat_freqs[-1])

    f_left = BASE_FREQ
    f_right = BASE_FREQ + beat_freqs
    f_sub_left = BASE_FREQ * 0.5
    f_sub_right = (BASE_FREQ * 0.5) + beat_freqs

    # Непрерывное накопление фазы (без щелчков при изменении частоты)
    d_phase_l = (2.0 * np.pi * f_left / SAMPLE_RATE) * np.ones(frames, dtype=np.float64)
    d_phase_r = 2.0 * np.pi * f_right / SAMPLE_RATE
    d_phase_sub_l = (2.0 * np.pi * f_sub_left / SAMPLE_RATE) * np.ones(frames, dtype=np.float64)
    d_phase_sub_r = 2.0 * np.pi * f_sub_right / SAMPLE_RATE

    phases_l = phase_l + np.cumsum(d_phase_l)
    phases_r = phase_r + np.cumsum(d_phase_r)
    phases_sub_l = phase_sub_l + np.cumsum(d_phase_sub_l)
    phases_sub_r = phase_sub_r + np.cumsum(d_phase_sub_r)

    two_pi = 2.0 * np.pi
    phase_l = float(phases_l[-1] % two_pi)
    phase_r = float(phases_r[-1] % two_pi)
    phase_sub_l = float(phases_sub_l[-1] % two_pi)
    phase_sub_r = float(phases_sub_r[-1] % two_pi)

    left_tone = 0.6 * np.sin(phases_l) + 0.3 * np.sin(phases_sub_l)
    right_tone = 0.6 * np.sin(phases_r) + 0.3 * np.sin(phases_sub_r)

    # Медленная дышащая модуляция розового шума (0.15 Гц)
    d_phase_b = 2.0 * np.pi * 0.15 / SAMPLE_RATE
    phases_b = phase_breath + np.arange(1, frames + 1, dtype=np.float64) * d_phase_b
    phase_breath = float(phases_b[-1] % two_pi)
    breath_mod = 0.6 + 0.4 * np.sin(phases_b)

    end_idx = pink_idx + frames
    if end_idx <= pink_len:
        pink_chunk = pink_buffer[pink_idx:end_idx]
    else:
        first_part = pink_len - pink_idx
        pink_chunk = np.concatenate((pink_buffer[pink_idx:], pink_buffer[:frames - first_part]))
    pink_idx = end_idx % pink_len

    pink_layer = pink_chunk * breath_mod * 0.18
    fade_in = np.clip(t_block / 1.5, 0.0, 1.0)

    left = (left_tone * 0.35 + pink_layer) * 0.6 * fade_in
    right = (right_tone * 0.35 + pink_layer) * 0.6 * fade_in

    outdata[:, 0] = np.clip(left, -1.0, 1.0).astype(np.float32)
    outdata[:, 1] = np.clip(right, -1.0, 1.0).astype(np.float32)


def get_rhythm_stage(freq):
    """Определяет текущую стадию мозгового ритма по частоте."""
    if freq >= 12.0:
        return "Beta"
    elif freq >= 8.0:
        return "Alpha"
    return "Theta"


def hsv_to_rgb(h, s, v):
    i = int(h * 6.0)
    f = (h * 6.0) - i
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    i = i % 6
    if i == 0:
        r, g, b = v, t, p
    elif i == 1:
        r, g, b = q, v, p
    elif i == 2:
        r, g, b = p, v, t
    elif i == 3:
        r, g, b = p, q, v
    elif i == 4:
        r, g, b = t, p, v
    else:
        r, g, b = v, p, q
    return int(r * 255), int(g * 255), int(b * 255)


class Spark:
    """Блестки звездного вихря."""
    def __init__(self, max_r):
        self.max_r = max_r
        self.reset(True)

    def reset(self, init=False):
        self.dist = random.uniform(10, self.max_r) if init else random.uniform(2, 20)
        self.angle = random.uniform(0, 2 * math.pi)
        self.speed = random.uniform(1.5, 4.0)
        self.spin = random.uniform(-0.02, 0.02)
        self.hue_shift = random.random()
        self.size = random.uniform(1.5, 4.0)

    def update(self, boost):
        self.dist += self.speed * (1.0 + boost * 4.0) * (0.3 + self.dist / self.max_r)
        self.angle += self.spin * (1.0 + boost * 2.5)
        if self.dist > self.max_r:
            self.reset()


class TunnelRing:
    """Кольца бесконечного туннеля Диптауна."""
    def __init__(self, z):
        self.z = z  # Глубина от 0.02 (близко) до 1.0 (далеко в центре)

    def update(self, dt, boost):
        self.z -= dt * (0.25 + boost * 0.7)
        if self.z <= 0.02:
            self.z += 1.0


def render_eye(surface, eye_rect, eye_cx, eye_cy, eye_sign, w, max_r,
               elapsed, tunnel_alpha, base_hue, rings, sparks, vr_mode, breath):
    """Отрисовывает сцену для одного вьюпорта (обычный экран или глаз VR с параллаксом)."""
    surface.set_clip(eye_rect)

    # Плоскость схождения взгляда и максимальный стерео-сдвиг
    z_conv = 0.35
    parallax_max = (w * 0.010) if vr_mode else 0.0
    scale = 0.72 if vr_mode else 1.0

    # Стадия 2: Туннель Диптауна проявляется после 15-й секунды погружения
    if tunnel_alpha > 0:
        for ring in sorted(rings, key=lambda r: r.z, reverse=True):
            radius = int((1.0 / ring.z) * 45 * scale)
            if 5 < radius < max_r * 1.2:
                shift_x = int(eye_sign * parallax_max * (ring.z - z_conv))
                rcx = eye_cx + shift_x
                rot = elapsed * 0.4 + ring.z * 3.0
                ring_hue = (base_hue + ring.z * 0.4) % 1.0
                ring_color = hsv_to_rgb(ring_hue, 0.8, 0.7 * tunnel_alpha * (1.0 - ring.z * 0.6))

                pts = []
                for k in range(8):
                    a = rot + (2 * math.pi * k / 8)
                    px = int(rcx + math.cos(a) * radius)
                    py = int(eye_cy + math.sin(a) * radius)
                    pts.append((px, py))
                pygame.draw.polygon(surface, ring_color, pts, width=2)

    # Стадия 1: Звездный вихрь и калейдоскоп блесток
    for spark in sparks:
        s_color = hsv_to_rgb((base_hue + spark.hue_shift * 0.35) % 1.0, 0.85, 0.95)
        spark_z = max(0.0, 1.0 - (spark.dist / spark.max_r))
        shift_x = int(eye_sign * parallax_max * (spark_z - z_conv))
        scx = eye_cx + shift_x
        dist_scaled = spark.dist * scale
        sz = int(spark.size * (0.3 + spark.dist / spark.max_r) * (1.0 + breath * 0.9) * (0.85 if vr_mode else 1.0))
        sz = max(1, sz)

        for ray in range(8):
            theta = spark.angle + (2 * math.pi * ray / 8)
            x = int(scx + math.cos(theta) * dist_scaled)
            y = int(eye_cy + math.sin(theta) * dist_scaled)
            pygame.draw.circle(surface, s_color, (x, y), sz)

    # Якорь фокусировки взгляда в центре (нулевой параллакс для комфортного сведения глаз в VR)
    anchor_r = int((6 + breath * 30 + math.sin(elapsed * 2.5) * 2) * scale)
    anchor_col = hsv_to_rgb((base_hue + 0.5) % 1.0, 0.35, 1.0)
    pygame.draw.circle(surface, anchor_col, (eye_cx, eye_cy), max(2, anchor_r), width=2)
    pygame.draw.circle(surface, (235, 245, 255), (eye_cx, eye_cy), max(2, int((4 + breath * 7) * scale)))

    surface.set_clip(None)


def main():
    global MIC_SENSITIVITY, audio_active, pink_buffer, pink_len

    pygame.init()
    if pygame.mixer.get_init():
        pygame.mixer.quit()

    screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    w, h = screen.get_size()
    cx, cy = w // 2, h // 2
    max_r = math.hypot(cx, cy)

    pygame.display.set_caption("NeuroDive v1.1.0 // DIBENKO PROTOCOL")
    clock = pygame.time.Clock()

    # Подготовка бесшовного розового шума и запуск потокового аудиосинтеза
    pink_buffer = generate_seamless_pink_noise(20)
    pink_len = len(pink_buffer)

    out_stream = sd.OutputStream(
        samplerate=SAMPLE_RATE,
        channels=2,
        dtype="float32",
        blocksize=1024,
        callback=audio_out_callback,
    )
    out_stream.start()

    mic_stream = None
    mic_available = False
    try:
        mic_stream = sd.InputStream(
            callback=audio_in_callback,
            channels=1,
            samplerate=SAMPLE_RATE,
        )
        mic_stream.start()
        mic_available = True
    except Exception:
        mic_available = False

    trail = pygame.Surface((w, h))
    trail.set_alpha(38)
    trail.fill((4, 4, 12))

    sparks = [Spark(max_r) for _ in range(110)]
    rings = [TunnelRing(i / 14.0) for i in range(1, 15)]

    font_names = "Consolas,DejaVuSansMono,LiberationMono,Arial"
    font = pygame.font.SysFont(font_names, 17)
    font_vr = pygame.font.SysFont(font_names, 13)

    vr_mode = False
    start_time = time.time()
    last_time = start_time
    total_sec = SESSION_MINUTES * 60
    running = True

    try:
        while running:
            now = time.time()
            dt = min(0.1, max(0.0, now - last_time))
            last_time = now
            elapsed = now - start_time
            remaining = max(0, total_sec - elapsed)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_v:
                        vr_mode = not vr_mode
                        screen.fill((4, 4, 12))
                    elif event.key == pygame.K_UP:
                        MIC_SENSITIVITY = min(200.0, MIC_SENSITIVITY + 10.0)
                    elif event.key == pygame.K_DOWN:
                        MIC_SENSITIVITY = max(5.0, MIC_SENSITIVITY - 10.0)

            # Принудительный выброс по «Таймеру» (плавный безопасный выход без стробоскопа)
            if remaining <= 0:
                audio_active = False
                fade_steps = 45
                for step in range(fade_steps):
                    for ev in pygame.event.get():
                        if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                            running = False
                            break
                    if not running:
                        break
                    v = step / float(fade_steps)
                    screen.fill((int(8 + 30 * v), int(12 + 40 * v), int(24 + 55 * v)))
                    msg_col = (int(190 + 65 * v), int(95 + 35 * v), int(95 + 35 * v))
                    if vr_mode:
                        for eye_cx in (w // 4, w // 2 + (w - w // 2) // 2):
                            m1 = font_vr.render("ТАЙМЕР: СЕАНС ЗАВЕРШЕН", True, msg_col)
                            m2 = font_vr.render("ВЫБРОС В РЕАЛЬНОСТЬ", True, msg_col)
                            screen.blit(m1, m1.get_rect(center=(eye_cx, cy - 10)))
                            screen.blit(m2, m2.get_rect(center=(eye_cx, cy + 12)))
                        pygame.draw.line(screen, (0, 0, 0), (w // 2, 0), (w // 2, h), 4)
                    else:
                        msg = font.render("ТАЙМЕР: СЕАНС ЗАВЕРШЕН. ВЫБРОС В РЕАЛЬНОСТЬ.", True, msg_col)
                        screen.blit(msg, msg.get_rect(center=(cx, cy)))
                    pygame.display.flip()
                    clock.tick(30)

                wait_start = time.time()
                while running and time.time() - wait_start < 2.5:
                    for ev in pygame.event.get():
                        if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                            running = False
                    clock.tick(30)
                break

            screen.blit(trail, (0, 0))

            # Плавное перетекание «глубинного цвета»
            base_hue = (elapsed * 0.035 + breath_level * 0.12) % 1.0
            tunnel_alpha = min(1.0, max(0.0, (elapsed - 15.0) / 10.0))

            # Обновление физики один раз за кадр для синхронности обоих глаз в VR
            if tunnel_alpha > 0:
                for ring in rings:
                    ring.update(dt, breath_level)
            for spark in sparks:
                spark.update(breath_level)

            # Параметры HUD
            mins, secs = divmod(int(remaining), 60)
            phase = "СТАДИЯ 1: КАЛЕЙДОСКОП" if elapsed < 15 else "СТАДИЯ 2: ТУННЕЛЬ"
            rhythm_stage = get_rhythm_stage(current_beat_freq)
            mic_str = f"{int(MIC_SENSITIVITY)}" if mic_available else "НЕТ"

            if vr_mode:
                half_w = w // 2
                left_rect = pygame.Rect(0, 0, half_w, h)
                right_rect = pygame.Rect(half_w, 0, w - half_w, h)
                left_cx = half_w // 2
                right_cx = half_w + (w - half_w) // 2

                render_eye(
                    screen, left_rect, left_cx, cy, -1, w, max_r,
                    elapsed, tunnel_alpha, base_hue, rings, sparks, True, breath_level
                )
                render_eye(
                    screen, right_rect, right_cx, cy, +1, w, max_r,
                    elapsed, tunnel_alpha, base_hue, rings, sparks, True, breath_level
                )

                # Четкая разделительная граница между окулярами
                pygame.draw.line(screen, (0, 0, 0), (half_w, 0), (half_w, h), 4)

                vr_line1 = f"VR | {phase} | {mins:02d}:{secs:02d}"
                vr_line2 = f"РИТМ: {current_beat_freq:.2f} Гц [{rhythm_stage}] | БИО: {int(breath_level * 100):02d}%"
                for eye_rect, eye_cx in ((left_rect, left_cx), (right_rect, right_cx)):
                    screen.set_clip(eye_rect)
                    h1 = font_vr.render(vr_line1, True, (95, 115, 145))
                    h2 = font_vr.render(vr_line2, True, (95, 115, 145))
                    screen.blit(h1, h1.get_rect(center=(eye_cx, h - 42)))
                    screen.blit(h2, h2.get_rect(center=(eye_cx, h - 22)))
                screen.set_clip(None)
            else:
                full_rect = pygame.Rect(0, 0, w, h)
                render_eye(
                    screen, full_rect, cx, cy, 0, w, max_r,
                    elapsed, tunnel_alpha, base_hue, rings, sparks, False, breath_level
                )

                hud = font.render(
                    f"{phase} | РИТМ: {current_beat_freq:.2f} Гц [{rhythm_stage}] | "
                    f"ТАЙМЕР: {mins:02d}:{secs:02d} | БИО: {int(breath_level * 100):02d}% | "
                    f"МИКР (↑/↓): {mic_str} | V: VR | ESC - выход",
                    True, (95, 115, 145)
                )
                screen.blit(hud, (20, h - 32))

            pygame.display.flip()
            clock.tick(60)
    finally:
        audio_active = False
        if mic_stream is not None:
            mic_stream.stop()
            mic_stream.close()
        out_stream.stop()
        out_stream.close()
        pygame.quit()


if __name__ == "__main__":
    main()
