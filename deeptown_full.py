import math
import time
import random
import numpy as np
import pygame
import sounddevice as sd

# --- ГЛОБАЛЬНЫЕ НАСТРОЙКИ ДИП-ПРОГРАММЫ ---
SAMPLE_RATE = 44100
BASE_FREQ = 160.0          # Глубокий несущий тон
THETA_BEAT = 7.83          # Резонанс Шумана (пограничное состояние транса)
SESSION_MINUTES = 15       # Таймер принудительного выброса (в минутах)
MIC_SENSITIVITY = 45.0     # Начальная чувствительность микрофона (меняется стрелками ВВЕРХ/ВНИЗ)

breath_level = 0.0

def audio_callback(indata, frames, time_info, status):
    """Считывает уровень дыхания/звука с микрофона в реальном времени."""
    global breath_level, MIC_SENSITIVITY
    rms = np.linalg.norm(indata) / np.sqrt(len(indata))
    target = min(1.0, rms * MIC_SENSITIVITY)
    breath_level = breath_level * 0.85 + target * 0.15

def generate_pink_noise(samples):
    """Генерирует мягкий розовый шум (эффект информационного кокона)."""
    uneven = samples % 2
    X = np.random.randn(samples // 2 + 1 + uneven) + 1j * np.random.randn(samples // 2 + 1 + uneven)
    S = np.sqrt(np.arange(len(X)) + 1.)
    y = (np.fft.irfft(X / S)).real
    if uneven:
        y = y[:-1]
    return y / np.max(np.abs(y))

def generate_deep_soundscape(duration_sec=12):
    """Создает многослойный звук: бинауральный транс-ритм + пульсирующий розовый шум."""
    num_samples = int(SAMPLE_RATE * duration_sec)
    t = np.linspace(0, duration_sec, num_samples, endpoint=False)
    
    # 1. Бинауральные волны (левое ухо 160 Гц, правое 167.83 Гц)
    left_tone = 0.6 * np.sin(2 * np.pi * BASE_FREQ * t) + 0.3 * np.sin(2 * np.pi * (BASE_FREQ * 0.5) * t)
    right_tone = 0.6 * np.sin(2 * np.pi * (BASE_FREQ + THETA_BEAT) * t) + 0.3 * np.sin(2 * np.pi * (BASE_FREQ * 0.5 + THETA_BEAT) * t)
    
    # 2. Розовый шум с медленной «дышащей» модуляцией (0.15 Гц — ритм глубокого дыхания)
    pink = generate_pink_noise(num_samples)
    breath_mod = 0.6 + 0.4 * np.sin(2 * np.pi * 0.15 * t)
    pink_layer = pink * breath_mod * 0.18
    
    left = left_tone * 0.35 + pink_layer
    right = right_tone * 0.35 + pink_layer
    
    # Бесшовная склейка цикла
    fade = int(SAMPLE_RATE * 0.15)
    fade_in = np.linspace(0, 1, fade)
    fade_out = np.linspace(1, 0, fade)
    left[:fade] *= fade_in
    left[-fade:] *= fade_out
    right[:fade] *= fade_in
    right[-fade:] *= fade_out

    stereo = np.vstack((left, right)).T
    audio_data = (np.clip(stereo, -1.0, 1.0) * 32767 * 0.6).astype(np.int16)
    return np.ascontiguousarray(audio_data)

def hsv_to_rgb(h, s, v):
    i = int(h * 6.0)
    f = (h * 6.0) - i
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    i = i % 6
    if i == 0: r, g, b = v, t, p
    elif i == 1: r, g, b = q, v, p
    elif i == 2: r, g, b = p, v, t
    elif i == 3: r, g, b = p, q, v
    elif i == 4: r, g, b = t, p, v
    elif i == 5: r, g, b = v, p, q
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
        self.z = z  # Глубина от 0.01 (близко) до 1.0 (далеко в центре)

    def update(self, dt, boost):
        self.z -= dt * (0.25 + boost * 0.7)
        if self.z <= 0.02:
            self.z += 1.0

def main():
    global MIC_SENSITIVITY
    pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 2048)
    pygame.init()
    
    screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    w, h = screen.get_size()
    cx, cy = w // 2, h // 2
    max_r = math.hypot(cx, cy)
    
    pygame.display.set_caption("DEEP_PROGRAM // DIBENKO PROTOCOL")
    clock = pygame.time.Clock()
    
    soundscape = generate_deep_soundscape(12)
    sound = pygame.sndarray.make_sound(soundscape)
    sound.play(loops=-1)
    
    mic_stream = sd.InputStream(callback=audio_callback, channels=1, samplerate=SAMPLE_RATE)
    mic_stream.start()
    
    trail = pygame.Surface((w, h))
    trail.set_alpha(38)
    trail.fill((4, 4, 12))
    
    sparks = [Spark(max_r) for _ in range(110)]
    rings = [TunnelRing(i / 14.0) for i in range(1, 15)]
    font = pygame.font.SysFont("Consolas", 17)
    
    start_time = time.time()
    last_time = start_time
    total_sec = SESSION_MINUTES * 60
    running = True

    try:
        while running:
            now = time.time()
            dt = now - last_time
            last_time = now
            elapsed = now - start_time
            remaining = max(0, total_sec - elapsed)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_UP:
                        MIC_SENSITIVITY = min(200.0, MIC_SENSITIVITY + 10.0)
                    elif event.key == pygame.K_DOWN:
                        MIC_SENSITIVITY = max(5.0, MIC_SENSITIVITY - 10.0)

            # Принудительный выброс по «Таймеру» из книги
            if remaining <= 0:
                sound.stop()
                for _ in range(3):
                    screen.fill((255, 255, 255))
                    pygame.display.flip()
                    time.sleep(0.08)
                    screen.fill((0, 0, 0))
                    pygame.display.flip()
                    time.sleep(0.08)
                msg = font.render("ТАЙМЕР: СЕАНС ЗАВЕРШЕН. ВЫБРОС В РЕАЛЬНОСТЬ.", True, (255, 90, 90))
                screen.blit(msg, msg.get_rect(center=(cx, cy)))
                pygame.display.flip()
                time.sleep(3.5)
                break

            screen.blit(trail, (0, 0))
            
            # Плавное перетекание «глубинного цвета»
            base_hue = (elapsed * 0.035 + breath_level * 0.12) % 1.0
            
            # Стадия 2: Туннель Диптауна проявляется после 15-й секунды погружения
            tunnel_alpha = min(1.0, max(0.0, (elapsed - 15.0) / 10.0))
            if tunnel_alpha > 0:
                for ring in sorted(rings, key=lambda r: r.z, reverse=True):
                    ring.update(dt, breath_level)
                    radius = int((1.0 / ring.z) * 45)
                    if 5 < radius < max_r * 1.2:
                        rot = elapsed * 0.4 + ring.z * 3.0
                        ring_hue = (base_hue + ring.z * 0.4) % 1.0
                        ring_color = hsv_to_rgb(ring_hue, 0.8, 0.7 * tunnel_alpha * (1.0 - ring.z * 0.6))
                        
                        # Рисуем 8-угольный портал
                        pts = []
                        for k in range(8):
                            a = rot + (2 * math.pi * k / 8)
                            px = int(cx + math.cos(a) * radius)
                            py = int(cy + math.sin(a) * radius)
                            pts.append((px, py))
                        pygame.draw.polygon(screen, ring_color, pts, width=2)

            # Стадия 1: Звездный вихрь и калейдоскоп блесток (работает постоянно)
            for spark in sparks:
                spark.update(breath_level)
                s_color = hsv_to_rgb((base_hue + spark.hue_shift * 0.35) % 1.0, 0.85, 0.95)
                for ray in range(8):
                    theta = spark.angle + (2 * math.pi * ray / 8)
                    x = int(cx + math.cos(theta) * spark.dist)
                    y = int(cy + math.sin(theta) * spark.dist)
                    sz = int(spark.size * (0.3 + spark.dist / max_r) * (1.0 + breath_level * 0.9))
                    pygame.draw.circle(screen, s_color, (x, y), max(1, sz))

            # Якорь фокусировки взгляда в центре (пульсирует в ритме дыхания)
            anchor_r = int(6 + breath_level * 30 + math.sin(elapsed * 2.5) * 2)
            anchor_col = hsv_to_rgb((base_hue + 0.5) % 1.0, 0.35, 1.0)
            pygame.draw.circle(screen, anchor_col, (cx, cy), anchor_r, width=2)
            pygame.draw.circle(screen, (235, 245, 255), (cx, cy), max(3, int(4 + breath_level * 7)))

            # Строка статуса дип-программы внизу
            mins, secs = divmod(int(remaining), 60)
            phase = "СТАДИЯ 1: КАЛЕЙДОСКОП" if elapsed < 15 else "СТАДИЯ 2: ПОГРУЖЕНИЕ В ТУННЕЛЬ"
            hud = font.render(
                f"{phase} | ТАЙМЕР: {mins:02d}:{secs:02d} | БИО-ОТКЛИК: {int(breath_level*100):02d}% | МИКРОФОН (Вверх/Вниз): {int(MIC_SENSITIVITY)} | ESC - выход",
                True, (95, 115, 145)
            )
            screen.blit(hud, (20, h - 32))

            pygame.display.flip()
            clock.tick(60)
    finally:
        mic_stream.stop()
        mic_stream.close()
        sound.stop()
        pygame.quit()

if __name__ == "__main__":
    main()
