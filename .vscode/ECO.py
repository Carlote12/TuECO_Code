import asyncio
import io
import json
import os
import queue
import threading
import time
import urllib.request
import webbrowser
from datetime import date, datetime

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import av
import edge_tts
import numpy as np
import serial
import serial.tools.list_ports
import sounddevice as sd
from faster_whisper import WhisperModel
from flask import Flask, jsonify, request, send_from_directory

MODELO_OLLAMA = "llama3.2:3b"
VOZ_ECO = "es-AR-TomasNeural"
UMBRAL_SACUDIDA = 15000
UMBRAL_LUZ_GENERAL = 42000  # valor fijo para no calibrar siempre

MAX_GUARDADO = 30
MENSAJES_A_IA = 6

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARCHIVO_HISTORIAL = os.path.join(BASE_DIR, "historial_eco.json")
ARCHIVO_CALENDARIO = os.path.join(BASE_DIR, "calendario_eco.json")

CARAS_IA = [
    "TIERNO",
    "FELIZ",
    "MOTIVADO",
    "PENSATIVO",
    "TRISTE",
    "SORPRENDIDO",
    "CARINOSO",
]

# Pines Pico 2: OLED y MPU en GP4/GP5 | Audio GP10/11/12 | LDR GP26 | Botones GP13/14/15
PROGRAMA = """
import sys, select, math, struct, framebuf, micropython
from machine import Pin, ADC, I2C, I2S
from time import sleep, ticks_ms, ticks_diff, ticks_add

UMBRAL_SAC = __UMBRAL_SAC__
UMBRAL_LUZ = __UMBRAL_LUZ__
MARGEN_LUZ = 3000
DURACION_SUSTO_MS = 3500
LIMITE_VOZ_MS = 15000

luz = ADC(26)
i2c = I2C(0, sda=Pin(4), scl=Pin(5), freq=400000)

b1 = Pin(13, Pin.IN)
b2 = Pin(14, Pin.IN)
b3 = Pin(15, Pin.IN)
sleep(0.05)
rep1, rep2, rep3 = b1.value(), b2.value(), b3.value()

audio = I2S(0, sck=Pin(10), ws=Pin(11), sd=Pin(12),
            mode=I2S.TX, bits=16, format=I2S.MONO, rate=16000, ibuf=8192)
silencio = bytearray(512)

hay_mpu = True
try:
    i2c.writeto_mem(0x68, 0x6B, b"\\x00")
except Exception:
    hay_mpu = False

buf_oled = bytearray(128 * 8)
fb = framebuf.FrameBuffer(buf_oled, 128, 64, framebuf.MONO_VLSB)
hay_oled = True
try:
    for cmd in (0xAE, 0x20, 0x02, 0x40, 0xA1, 0xA8, 0x3F,
                0xC8, 0xD3, 0x00, 0xDA, 0x12, 0xD5, 0x80,
                0xD9, 0xF1, 0xDB, 0x30, 0x81, 0xFF, 0xA4,
                0xA6, 0x8D, 0x14, 0xAF):
        i2c.writeto(0x3c, bytes([0x80, cmd]))
except Exception:
    hay_oled = False

def mostrar_oled():
    if not hay_oled:
        return
    try:
        for p in range(8):
            i2c.writeto(0x3c, bytes([0x80, 0xB0 + p, 0x80, 0x02, 0x80, 0x10]))
            i = 128 * p
            i2c.writeto(0x3c, b"\\x40" + buf_oled[i:i + 128])
    except Exception:
        pass

def mostrar_boca():
    if not hay_oled:
        return
    try:
        for p in (4, 5, 6):
            i2c.writeto(0x3c, bytes([0x80, 0xB0 + p, 0x80, 0x09, 0x80, 0x13]))
            i = 128 * p + 55
            i2c.writeto(0x3c, b"\\x40" + buf_oled[i:i + 19])
    except Exception:
        pass

def rrect(x, y, w, h, r, c=1):
    fb.fill_rect(x + r, y, w - 2 * r, h, c)
    fb.fill_rect(x, y + r, w, h - 2 * r, c)
    for dy in range(r):
        dx = int((r * r - (r - 1 - dy) ** 2) ** 0.5)
        fb.hline(x + r - dx, y + dy, w - 2 * (r - dx), c)
        fb.hline(x + r - dx, y + h - 1 - dy, w - 2 * (r - dx), c)

def circ(cx, cy, r, c=1):
    for dy in range(-r, r + 1):
        dx = int((r * r - dy * dy) ** 0.5)
        fb.hline(cx - dx, cy + dy, 2 * dx + 1, c)

def arco(cx, cy, r, g=3, arriba=False, c=1):
    ri2 = max(0, r - g) ** 2
    ro2 = r * r
    for dy in (range(-r, 1) if arriba else range(0, r + 1)):
        for dx in range(-r, r + 1):
            if ri2 <= dx * dx + dy * dy <= ro2:
                fb.pixel(cx + dx, cy + dy, c)

def chispa(cx, cy, t=2):
    if t <= 1:
        fb.fill_rect(cx, cy, 2, 2, 1)
    else:
        fb.hline(cx - t, cy, t * 2 + 1, 1)
        fb.vline(cx, cy - t, t * 2 + 1, 1)
        fb.fill_rect(cx - 1, cy - 1, 3, 3, 1)

def corazon(cx, cy, grande=False):
    filas = (
        (-3, -4, 3), (-3, 2, 3), (-2, -5, 5), (-2, 1, 5),
        (-1, -5, 11), (0, -5, 11), (1, -4, 9), (2, -3, 7),
        (3, -2, 5), (4, -1, 3), (5, 0, 1)
    ) if grande else (
        (-2, -2, 2), (-2, 1, 2), (-1, -3, 7), (0, -3, 7),
        (1, -2, 5), (2, -1, 3), (3, 0, 1)
    )
    for dy, dx, w in filas:
        fb.hline(cx + dx, cy + dy, w, 1)

def tri(xt, yt, xi, xd, yb):
    h = max(1, yb - yt)
    for y in range(yt, yb + 1):
        t = y - yt
        x1 = xt + ((xi - xt) * t) // h
        x2 = xt + ((xd - xt) * t) // h
        if x1 > x2:
            x1, x2 = x2, x1
        fb.hline(x1, y, x2 - x1 + 1, 1)

def tono(freq=660, dur=0.07, amp=4500):
    m = 16000 // freq
    ciclo = bytearray(m * 2)
    for i in range(m):
        struct.pack_into("<h", ciclo, i * 2, int(amp * math.sin(2 * math.pi * i / m)))
    for _ in range(max(1, int(dur * freq))):
        audio.write(ciclo)
    audio.write(silencio)

def boca_hablando(nivel):
    if not hay_oled:
        return
    fb.fill_rect(55, 36, 19, 18, 0)
    if nivel == 0:
        arco(64, 39, 6, 2, False)
    elif nivel == 1:
        rrect(58, 41, 12, 6, 2, 1)
        fb.fill_rect(60, 43, 8, 2, 0)
    elif nivel == 2:
        rrect(57, 39, 14, 10, 4, 1)
        rrect(60, 42, 8, 4, 1, 0)
    else:
        rrect(56, 38, 16, 13, 5, 1)
        rrect(59, 41, 10, 7, 3, 0)
    mostrar_boca()

def dibujar_cara(nombre, ox=0, oy=0):
    if not hay_oled:
        return
    fb.fill(0)
    if nombre == "FELIZ":
        arco(36, 35, 14, 5, True)
        arco(92, 35, 14, 5, True)
        arco(64, 38, 7, 3, False)
        chispa(14, 14)
        chispa(114, 14)
    elif nombre == "MOTIVADO":
        rrect(20, 20, 34, 28, 7)
        rrect(74, 20, 34, 28, 7)
        for dy in range(14):
            xi = 20 + (34 * dy) // 13
            xd = 108 - (34 * dy) // 13
            if 54 - xi > 0:
                fb.hline(xi, 20 + dy, 54 - xi, 0)
            if xd - 74 > 0:
                fb.hline(74, 20 + dy, xd - 74, 0)
        chispa(16, 15, 1)
        chispa(52, 12)
        chispa(108, 11)
    elif nombre == "CARINOSO":
        rrect(24, 14, 28, 28, 8)
        rrect(76, 14, 28, 28, 8)
        arco(64, 37, 8, 3, False)
        fb.fill_rect(14, 46, 10, 3, 1)
        fb.fill_rect(104, 46, 10, 3, 1)
        chispa(112, 10)
    elif nombre == "PENSATIVO":
        rrect(28, 12, 26, 26, 7)
        rrect(80, 15, 26, 21, 7)
        fb.fill_rect(57, 46, 14, 3, 1)
        circ(116, 10, 2)
        circ(111, 17, 1)
    elif nombre == "TRISTE":
        rrect(22, 18, 28, 28, 7)
        rrect(78, 18, 28, 28, 7)
        for dy in range(12):
            xi = 50 - (28 * dy) // 11
            xd = 78 + (28 * dy) // 11
            if xi - 22 > 0:
                fb.hline(22, 18 + dy, xi - 22, 0)
            if 106 - xd > 0:
                fb.hline(xd, 18 + dy, 106 - xd, 0)
        arco(64, 49, 6, 2, True)
    elif nombre == "SORPRENDIDO":
        rrect(22, 10, 28, 36, 9)
        rrect(78, 10, 28, 36, 9)
        circ(64, 46, 6, 1)
        circ(64, 46, 3, 0)
        chispa(12, 12)
        chispa(116, 12)
    elif nombre == "ESCUCHANDO":
        rrect(22, 23, 28, 24, 7)
        fb.fill_rect(24, 16, 24, 3, 1)
        rrect(76, 18, 30, 29, 8)
        arco(91, 14, 13, 3, True)
        circ(64, 43, 3)
    elif nombre == "DORMIDO":
        arco(36, 28, 13, 3, False)
        arco(92, 28, 13, 3, False)
        fb.fill_rect(60, 44, 8, 2, 1)
        fb.text("z", 102, 14, 1)
        fb.text("Z", 112, 4, 1)
    elif nombre == "ASUSTADO":
        rrect(20, 14, 30, 32, 8)
        circ(35 + ox, 30 + oy, 6, 0)
        circ(35 + ox, 30 + oy, 2, 1)
        rrect(78, 14, 30, 32, 8)
        circ(93 + ox, 30 + oy, 6, 0)
        circ(93 + ox, 30 + oy, 2, 1)
        for bx, by in ((56, 50), (60, 48), (64, 50), (68, 48)):
            fb.fill_rect(bx, by, 4, 3, 1)
        fb.fill_rect(115, 6, 3, 10, 1)
        fb.fill_rect(115, 19, 3, 3, 1)
    else:
        rrect(22, 16, 28, 30, 8)
        rrect(78, 16, 28, 30, 8)
        arco(64, 37, 7, 3, False)
    mostrar_oled()

def frame_carino(paso):
    if not hay_oled:
        return
    fb.fill(0)
    arco(40, 38, 13, 4, True)
    arco(88, 38, 13, 4, True)
    arco(64, 42, 7, 3, False)
    fb.fill_rect(22, 46, 8, 3, 1)
    fb.fill_rect(98, 46, 8, 3, 1)
    g = (paso % 2 == 0)
    corazon(16, 22 - ((paso * 3) % 14) // 2, g)
    corazon(112, 22 - (((paso + 2) * 3) % 14) // 2, not g)
    corazon(64, 15 - (paso % 4) * 2, g)
    mostrar_oled()

def ojo_x(cx, cy, der):
    for i in range(9):
        x = (cx - 5 + i) if der else (cx + 5 - i)
        dy = (i * 6) // 8
        fb.fill_rect(x, cy - 6 + dy, 3, 3, 1)
        fb.fill_rect(x, cy + 6 - dy, 3, 3, 1)

def anim_vomito():
    if not hay_oled:
        return
    for i in range(6):
        sh = -2 if i % 2 == 0 else 2
        fb.fill(0)
        ojo_x(36 + sh, 24, True)
        ojo_x(92 + sh, 24, False)
        fb.fill_rect(54 + sh, 44, 6, 3, 1)
        fb.fill_rect(60 + sh, 42, 8, 3, 1)
        fb.fill_rect(68 + sh, 44, 6, 3, 1)
        mostrar_oled()
        tono(260 - i * 18, 0.05)
        sleep(0.03)
    for f in range(14):
        sh = -1 if f % 2 == 0 else 1
        fb.fill(0)
        ojo_x(35 + sh, 22, True)
        ojo_x(93 + sh, 22, False)
        fb.fill_rect(112, 10 + (f % 4) * 2, 3, 5, 1)
        rrect(53, 34, 22, 12, 4, 1)
        rrect(56, 37, 16, 6, 2, 0)
        largo = min(22, 6 + f * 3)
        fb.fill_rect(58, 42, 12, largo, 1)
        for g in range(5):
            fb.fill_rect(55 + (g * 7 + f * 3) % 18, 44 + (g * 5 + f * 4) % max(4, largo), 2, 2, g % 2)
        ancho = min(54, 10 + f * 4)
        fb.fill_rect(64 - ancho // 2, 60, ancho, 4, 1)
        fb.fill_rect(64 - ancho // 3, 58, (ancho * 2) // 3, 2, 1)
        mostrar_oled()
        if f % 2 == 0:
            tono(180 + (f % 3) * 35, 0.05)
        sleep(0.05)
    fb.fill(0)
    for x0 in (36, 92):
        for k in range(-6, 7):
            fb.fill_rect(x0 + k, 24 + k, 2, 2, 1)
            fb.fill_rect(x0 + k, 24 - k, 2, 2, 1)
    fb.fill_rect(56, 46, 16, 3, 1)
    mostrar_oled()
    sleep(0.5)

def anim_pelota():
    if not hay_oled:
        return
    tono(520, 0.05)
    tono(780, 0.05)
    for i in range(12):
        fb.fill(0)
        bx = 10 + i * 9
        by = min(56, (16 + (i - 4) ** 2 * 2) if i < 8 else (46 + (i - 10) ** 2 * 2))
        rrect(10, 22, 18, 22, 5)
        rrect(34, 22, 18, 22, 5)
        px = min(4, i // 2)
        py = -3 if by < 30 else 3
        circ(19 + px, 33 + py, 3, 0)
        circ(43 + px, 33 + py, 3, 0)
        circ(31, 49, 3)
        circ(bx, by, 4)
        fb.hline(0, 62, 128, 1)
        mostrar_oled()
        sleep(0.05)
    tono(660, 0.05)
    tono(880, 0.05)
    for dx in (0, 24, 52, 82, 108):
        fb.fill(0)
        if dx < 100:
            rrect(10 + dx, 24, 18, 20, 5)
            rrect(34 + dx, 24, 18, 20, 5)
            fb.hline(max(0, dx - 16), 30, 14, 1)
            fb.hline(max(0, dx - 22), 38, 18, 1)
        circ(116, 56, 4)
        fb.hline(0, 62, 128, 1)
        mostrar_oled()
        sleep(0.045)
    for s in range(9):
        cx = 114 - s * 6
        hop = 6 if s % 2 else 0
        fb.fill(0)
        arco(cx - 18, 30 - hop, 9, 3, True)
        arco(cx + 18, 30 - hop, 9, 3, True)
        circ(cx, 44 - hop, 5)
        fb.pixel(cx - 1, 42 - hop, 0)
        fb.hline(0, 62, 128, 1)
        mostrar_oled()
        if s % 2:
            tono(700 + s * 25, 0.04)
        sleep(0.065)
    for by in (46, 54, 57, 51, 57):
        fb.fill(0)
        arco(36, 30, 13, 4, True)
        arco(92, 30, 13, 4, True)
        arco(64, 34, 7, 3, False)
        chispa(14, 12)
        chispa(114, 12)
        circ(64, by, 4)
        fb.hline(0, 62, 128, 1)
        mostrar_oled()
        sleep(0.075)
    for f, d in ((659, 0.06), (784, 0.06), (1046, 0.10)):
        tono(f, d)
    sleep(0.35)

PASOS_SCOOBA = ((-9, 0), (-5, 3), (0, 0), (5, 3), (9, 0), (5, 3), (0, 0), (-5, 3))

def frame_scooba(idx):
    if not hay_oled:
        return
    sw, by = PASOS_SCOOBA[idx % len(PASOS_SCOOBA)]
    fb.fill(0)
    cx = 64 + sw
    t = 3 if sw > 0 else (-3 if sw < 0 else 0)
    tri(cx - 14 + t, 5 + by, cx - 19, cx - 5, 19 + by)
    tri(cx + 14 + t, 5 + by, cx + 5, cx + 19, 19 + by)
    circ(cx, 25 + by, 14)
    circ(cx - 13, 27 + by, 5)
    circ(cx + 13, 27 + by, 5)
    rrect(cx - 14, 31 + by, 28, 22, 8)
    fb.fill_rect(cx - 16, 51 + by, 9, 4, 1)
    fb.fill_rect(cx + 7, 51 + by, 9, 4, 1)
    fb.fill_rect(cx - 8 + t, 21 + by, 3, 5, 0)
    fb.fill_rect(cx + 5 + t, 21 + by, 3, 5, 0)
    px = sw // 2
    p1y = 33 + by - (2 if idx % 2 == 0 else 0)
    p2y = 35 + by - (0 if idx % 2 == 0 else 2)
    for oxp, oyp in ((-6, p1y), (7, p2y)):
        circ(cx + oxp + px, oyp, 6, 0)
        circ(cx + oxp + px, oyp, 4, 1)
        fb.fill_rect(cx + oxp - 3 + px, oyp + 3, 6, 4, 1)
    for nx, ny in ((14, 22 if idx % 2 == 0 else 30), (108, 30 if idx % 2 == 0 else 22)):
        circ(nx, ny, 2)
        fb.vline(nx + 2, ny - 8, 9, 1)
        fb.fill_rect(nx + 2, ny - 8, 5, 2, 1)
    chispa(22, 48 if idx % 2 == 0 else 42, 1)
    chispa(104, 42 if idx % 2 == 0 else 48, 1)
    mostrar_oled()

def anim_scooba():
    if not hay_oled:
        return
    notas = (523, 659, 784, 659, 880, 784, 659, 784,
             587, 740, 880, 740, 988, 880, 784, 1046)
    for idx, freq in enumerate(notas):
        frame_scooba(idx)
        tono(freq, 0.10)
        sleep(0.05)

def recibir_audio(total):
    micropython.kbd_intr(-1)  # evita que un byte 0x03 del audio corte el programa
    rest = total
    ult_anim = ticks_ms()
    amp_max = 0
    niv_ant = -1
    try:
        print("E:OK")
        while rest > 0:
            if not poll.poll(2000):
                break
            datos = sys.stdin.buffer.read(200 if rest > 200 else rest)
            if not datos:
                break
            rest -= len(datos)
            if rest > 0:
                print("E:OK")
            buf = bytearray(datos)
            if len(buf) >= 2 and len(buf) % 2 == 0:
                ahora = ticks_ms()
                for i in range(0, len(buf) - 1, 20):
                    v = abs(struct.unpack_from("<h", buf, i)[0])
                    if v > amp_max:
                        amp_max = v
                if ticks_diff(ahora, ult_anim) >= 75:
                    niv = 0 if amp_max < 1200 else (1 if amp_max < 4500 else (2 if amp_max < 10000 else 3))
                    if niv != niv_ant:
                        boca_hablando(niv)
                        niv_ant = niv
                    amp_max = 0
                    ult_anim = ahora
                I2S.shift(buf=buf, bits=16, shift=0)
                audio.write(buf)
    finally:
        audio.write(silencio)
        dibujar_cara(cara_base)
        micropython.kbd_intr(3)
        print("E:FIN_AUDIO")

def leer_mov():
    d = i2c.readfrom_mem(0x68, 0x3B, 6)
    return struct.unpack(">hhh", d)

poll = select.poll()
poll.register(sys.stdin, select.POLLIN)

anterior = None
ultimo_susto = ticks_ms()
en_susto = False
inicio_susto = 0
cara_base = "TIERNO"
cara_despierto = "TIERNO"
auto_luz = True
esta_oscuro = False
ox_ant = oy_ant = 99
ref_x, ref_y, ref_z = (0, 0, 16384)
if hay_mpu:
    try:
        ref_x, ref_y, ref_z = leer_mov()
    except Exception:
        pass

b1_act = b1_fin = False
b1_ini = b1_ult = 0
pensando_desde = 0
b2_ant = False
b2_ult = 0
taps_b2 = []
en_carino = False
carino_hasta = carino_paso = carino_ft = 0
b3_ant = False
b3_ult = clicks_b3 = 0
vuelta = 0

dibujar_cara(cara_base)
for f, d in ((523, 0.06), (659, 0.06), (784, 0.09)):
    tono(f, d)
print("E:LISTO:MPU=" + ("1" if hay_mpu else "0") + ":OLED=" + ("1" if hay_oled else "0"))

while True:
    ahora = ticks_ms()

    if poll.poll(0):
        m = sys.stdin.readline().strip().upper()
        if m.startswith("HABLAR:"):
            en_susto = en_carino = False
            pensando_desde = 0
            try:
                recibir_audio(int(m[7:]))
            except Exception:
                print("E:FIN_AUDIO")
        elif m.startswith("CARA:"):
            cara_base = m[5:]
            if cara_base != "DORMIDO":
                cara_despierto = cara_base
            en_susto = en_carino = False
            pensando_desde = 0
            dibujar_cara(cara_base)
        elif m == "AUTO_LUZ:1":
            auto_luz = True
        elif m == "AUTO_LUZ:0":
            auto_luz = False
            if esta_oscuro:
                esta_oscuro = False
                cara_base = cara_despierto
                dibujar_cara(cara_base)
        elif m == "DORMIR":
            cara_base = "DORMIDO"
            en_susto = en_carino = False
            dibujar_cara("DORMIDO")
            tono(440, 0.10)
            tono(330, 0.16)
        elif m == "DESPERTAR":
            cara_base = cara_despierto
            en_susto = en_carino = False
            dibujar_cara(cara_base)
            tono(440, 0.07)
            tono(660, 0.09)
        anterior = None

    # si lo usan con bateria y tocan el boton azul, vuelve solo a la cara normal
    if pensando_desde and ticks_diff(ahora, pensando_desde) > 5000:
        pensando_desde = 0
        dibujar_cara(cara_base)

    p1 = (b1.value() != rep1)
    if p1 and not b1_act and not b1_fin and ticks_diff(ahora, b1_ult) > 120:
        b1_act = True
        b1_ini = ahora
        en_susto = en_carino = False
        pensando_desde = 0
        if cara_base == "DORMIDO":
            cara_base = cara_despierto
        print("E:BTN1_DOWN")
        dibujar_cara("ESCUCHANDO")
        tono(880, 0.04)
    elif p1 and b1_act and ticks_diff(ahora, b1_ini) >= LIMITE_VOZ_MS:
        b1_act = False
        b1_fin = True
        cara_base = "DORMIDO"
        print("E:BTN1_TIMEOUT")
        dibujar_cara("DORMIDO")
        tono(440, 0.10)
        tono(330, 0.16)
    elif not p1:
        if b1_act:
            b1_act = False
            b1_ult = ahora
            pensando_desde = ahora
            print("E:BTN1_UP")
            dibujar_cara("PENSATIVO")
            tono(660, 0.04)
        if b1_fin:
            b1_fin = False
            b1_ult = ahora

    if not b1_act:
        p2 = (b2.value() != rep2)
        if p2 and not b2_ant and ticks_diff(ahora, b2_ult) > 120:
            b2_ult = ahora
            en_susto = False
            pensando_desde = 0
            if cara_base == "DORMIDO":
                cara_base = cara_despierto
            taps_b2 = [t for t in taps_b2 if ticks_diff(ahora, t) < 4500]
            taps_b2.append(ahora)
            if len(taps_b2) >= 5:
                taps_b2 = []
                en_carino = False
                print("E:VOMITO")
                anim_vomito()
                dibujar_cara(cara_base)
                anterior = None
            else:
                en_carino = True
                carino_hasta = ticks_add(ahora, 2000)
                carino_paso += 1
                carino_ft = ahora
                print("E:CARINO")
                frame_carino(carino_paso)
                tono(784, 0.03)
                tono(1046, 0.04)
        b2_ant = p2

        if en_carino:
            if ticks_diff(carino_hasta, ahora) <= 0:
                en_carino = False
                dibujar_cara(cara_base)
            elif ticks_diff(ahora, carino_ft) >= 160:
                carino_paso += 1
                carino_ft = ahora
                frame_carino(carino_paso)

        p3 = (b3.value() != rep3)
        if p3 and not b3_ant and ticks_diff(ahora, b3_ult) > 90:
            b3_ult = ahora
            clicks_b3 += 1
            if clicks_b3 >= 2:
                clicks_b3 = 0
                en_susto = en_carino = False
                pensando_desde = 0
                if cara_base == "DORMIDO":
                    cara_base = cara_despierto
                print("E:BAILE")
                anim_scooba()
                dibujar_cara(cara_base)
                anterior = None
        b3_ant = p3

        if clicks_b3 == 1 and ticks_diff(ahora, b3_ult) > 220:
            clicks_b3 = 0
            en_susto = en_carino = False
            pensando_desde = 0
            if cara_base == "DORMIDO":
                cara_base = cara_despierto
            print("E:PELOTA")
            anim_pelota()
            dibujar_cara(cara_base)
            anterior = None

    if hay_mpu and not b1_act:
        try:
            x, y, z = leer_mov()
            cambio = 0
            if anterior is not None:
                cambio = abs(x - anterior[0]) + abs(y - anterior[1]) + abs(z - anterior[2])
                if not en_susto and cambio > UMBRAL_SAC and ticks_diff(ahora, ultimo_susto) > 1500:
                    en_susto = True
                    en_carino = False
                    ox_ant = oy_ant = 99
                    ultimo_susto = ahora
                    inicio_susto = ahora
                    print("E:SACUDIDA")
                    dibujar_cara("ASUSTADO", 0, 0)
                    for f in (900, 600, 900):
                        tono(f, 0.05)
            anterior = (x, y, z)
            if en_susto:
                if cambio > UMBRAL_SAC // 3:
                    inicio_susto = ahora
                ox = max(-6, min(6, (x - ref_x) // 1300))
                oy = max(-7, min(7, ((y - ref_y) + (z - ref_z) // 2) // 1300))
                if ox != ox_ant or oy != oy_ant:
                    dibujar_cara("ASUSTADO", ox, oy)
                    ox_ant, oy_ant = ox, oy
            elif vuelta % 40 == 0 and cambio < UMBRAL_SAC // 4:
                ref_x = (ref_x * 7 + x) // 8
                ref_y = (ref_y * 7 + y) // 8
                ref_z = (ref_z * 7 + z) // 8
        except Exception:
            pass

    if en_susto and ticks_diff(ahora, inicio_susto) > DURACION_SUSTO_MS:
        en_susto = False
        dibujar_cara(cara_base)

    vuelta += 1
    if vuelta % 30 == 0:
        v_luz = luz.read_u16()
        if auto_luz and not b1_act and not en_susto and not en_carino:
            if not esta_oscuro and v_luz > UMBRAL_LUZ + MARGEN_LUZ:
                esta_oscuro = True
                cara_base = "DORMIDO"
                dibujar_cara("DORMIDO")
                tono(440, 0.10)
                tono(330, 0.16)
                print("E:OSCURO:1")
            elif esta_oscuro and v_luz < UMBRAL_LUZ - MARGEN_LUZ:
                esta_oscuro = False
                cara_base = cara_despierto
                dibujar_cara(cara_base)
                tono(440, 0.07)
                tono(660, 0.09)
                print("E:OSCURO:0")
    sleep(0.01)
""".replace("__UMBRAL_SAC__", str(UMBRAL_SACUDIDA)).replace("__UMBRAL_LUZ__", str(UMBRAL_LUZ_GENERAL))

app = Flask(__name__)

pico = None
stream_audio = None
modelo_whisper = None
candado_serial = threading.Lock()
candado_datos = threading.Lock()
ok_audio = threading.Event()
fin_audio = threading.Event()
cola_eventos = queue.Queue()

estado = {
    "conectado": False,
    "puerto": None,
    "oscuro": False,
    "auto_luz": True,
    "hablando": False,
    "grabando": False,
    "ultimo_evento": "Listo para empezar",
    "cara": "TIERNO",
}

trozos_audio = []
inicio_grab = 0.0
corriendo = True


def cargar_json(ruta, defecto):
    if not os.path.exists(ruta):
        return defecto
    try:
        with open(ruta, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return defecto


def guardar_json(ruta, datos):
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=2)


historial = cargar_json(ARCHIVO_HISTORIAL, [])[-MAX_GUARDADO:]
calendario = cargar_json(ARCHIVO_CALENDARIO, [])


def resumen_calendario_para_ia():
    hoy = date.today()
    proximas = []
    for item in sorted(calendario, key=lambda x: x.get("fecha", "")):
        try:
            f = datetime.strptime(item["fecha"], "%Y-%m-%d").date()
            dias = (f - hoy).days
            if dias >= 0:
                cuando = "hoy" if dias == 0 else ("mañana" if dias == 1 else f"en {dias} días")
                proximas.append(f"- {item['materia']} ({item['fecha']}, {cuando}): {item['temas']}")
        except Exception:
            continue
    return "\n".join(proximas) if proximas else "No hay pruebas cargadas todavía."


def armar_sistema():
    hoy_txt = datetime.now().strftime("%d/%m/%Y %H:%M")
    pruebas_txt = resumen_calendario_para_ia()
    return (
        "Sos Eco, un amigo de estudio buena onda que acompaña a Carlo. "
        "Hablás en español de Argentina (usás vos), de forma simple, concisa y cercana, como un compañero "
        "que te explica fácil sin sonar robótico ni como una IA. "
        "Usá palabras cotidianas y respuestas directas (cortas y claras). "
        "No uses frases armadas como '¡Por supuesto!' ni emojis ni símbolos raros porque a veces se lee en voz alta. "
        "Ayudá a entender los temas de verdad sin hacer la tarea completa.\n"
        f"Fecha actual: {hoy_txt}.\n"
        f"Pruebas agendadas en el calendario:\n{pruebas_txt}\n"
        "CARAS disponibles: TIERNO, FELIZ, MOTIVADO, PENSATIVO, TRISTE, SORPRENDIDO, CARINOSO.\n"
        "Respondé siempre en JSON con 'explicacion' y 'cara'."
    )


def preguntar_ia(pregunta):
    esquema = {
        "type": "object",
        "properties": {
            "explicacion": {"type": "string"},
            "cara": {"type": "string", "enum": CARAS_IA},
        },
        "required": ["explicacion", "cara"],
    }
    with candado_datos:
        mensajes = [{"role": "system", "content": armar_sistema()}]
        for h in historial[-MENSAJES_A_IA:]:
            mensajes.append({"role": h["role"], "content": h["content"]})
        mensajes.append({"role": "user", "content": pregunta})

    datos = {
        "model": MODELO_OLLAMA,
        "stream": False,
        "format": esquema,
        "options": {"temperature": 0.65, "repeat_penalty": 1.2, "num_ctx": 2048},
        "messages": mensajes,
    }
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(datos).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        contenido = json.loads(r.read().decode("utf-8"))["message"]["content"]

    try:
        d = json.loads(contenido)
        explicacion = d.get("explicacion", "").strip()
        cara = str(d.get("cara", "TIERNO")).upper()
        if cara not in CARAS_IA:
            cara = "TIERNO"
    except Exception:
        explicacion, cara = contenido.strip(), "TIERNO"

    with candado_datos:
        marca = datetime.now().strftime("%H:%M")
        historial.append({"hora": marca, "role": "user", "content": pregunta})
        historial.append({"hora": marca, "role": "assistant", "content": explicacion, "cara": cara})
        del historial[:-MAX_GUARDADO]
        guardar_json(ARCHIVO_HISTORIAL, historial)

    estado["cara"] = cara
    return explicacion, cara


def generar_plan_estudio(prueba):
    hoy = date.today()
    try:
        f_prueba = datetime.strptime(prueba["fecha"], "%Y-%m-%d").date()
        dias = max(1, (f_prueba - hoy).days)
    except Exception:
        dias = 3

    prompt = (
        f"Armá un plan de estudio completo, claro y fácil de seguir para la prueba de {prueba['materia']}.\n"
        f"Temas que entran: {prueba['temas']}.\n"
        f"Fecha de la prueba: {prueba['fecha']} (faltan {dias} días).\n"
        "Reglas: escribí como un amigo que te ayuda a organizarte, con palabras simples y sin vueltas. "
        "Dividilo por días (Día 1, Día 2, etc., máximo 7 bloques si faltan muchos días), indicando qué estudiar "
        "cada día, un ejercicio o práctica corta y un consejo útil de repaso."
    )
    datos = {
        "model": MODELO_OLLAMA,
        "stream": False,
        "options": {"temperature": 0.6, "num_ctx": 2048},
        "messages": [
            {"role": "system", "content": "Sos Eco, un amigo de estudio claro, práctico y conciso. Hablás en español de Argentina (usás vos)."},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(datos).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))["message"]["content"].strip()


async def _generar_mp3(texto):
    mp3 = bytearray()
    async for trozo in edge_tts.Communicate(texto, VOZ_ECO).stream():
        if trozo["type"] == "audio":
            mp3.extend(trozo["data"])
    return bytes(mp3)


def decodificar_a_pcm(fuente):
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=16000)
    pcm = bytearray()
    with av.open(fuente) as cont:
        for frame in cont.decode(audio=0):
            for r in resampler.resample(frame):
                pcm.extend(r.to_ndarray().tobytes())
        for r in resampler.resample(None):
            pcm.extend(r.to_ndarray().tobytes())
    if len(pcm) % 2:
        pcm.pop()
    return bytes(pcm)


def enviar_pico(texto):
    if not pico or not estado["conectado"]:
        return
    try:
        with candado_serial:
            pico.write((texto + "\n").encode("utf-8"))
    except Exception:
        estado["conectado"] = False


def hablar_en_eco(texto, cara="TIERNO"):
    if not estado["conectado"] or not texto:
        return
    estado["hablando"] = True
    try:
        enviar_pico("CARA:" + cara)
        mp3 = asyncio.run(_generar_mp3(texto))
        pcm = decodificar_a_pcm(io.BytesIO(mp3))
        if not pcm:
            return
        ok_audio.clear()
        fin_audio.clear()
        enviar_pico(f"HABLAR:{len(pcm)}")
        for i in range(0, len(pcm), 200):
            if not ok_audio.wait(timeout=2.0):
                break
            ok_audio.clear()
            with candado_serial:
                pico.write(pcm[i:i + 200])
        fin_audio.wait(timeout=2.0)
    except Exception as e:
        print("Aviso de voz:", e)
    finally:
        estado["hablando"] = False


def buscar_pico():
    for p in serial.tools.list_ports.comports():
        if p.vid == 0x2E8A:
            return p.device
    return None


def conectar_y_guardar_pico():
    global pico
    if pico:
        try:
            pico.close()
        except Exception:
            pass
        pico = None

    puerto = buscar_pico()
    if not puerto:
        raise RuntimeError("No encontré a Eco. Revisá el cable USB y cerrá otros programas que usen la Pico.")

    p = serial.Serial(puerto, 115200, timeout=0.3, write_timeout=2)
    p.dtr = True
    time.sleep(0.2)
    p.reset_input_buffer()
    p.reset_output_buffer()

    # entra a Raw REPL y guarda main.py en la memoria de la Pico para que ande con bateria
    p.write(b"\x03\x03")
    time.sleep(0.3)
    p.write(b"\x03\x03")
    time.sleep(0.2)
    p.reset_input_buffer()

    p.write(b"\x01")
    resp = b""
    t0 = time.time()
    while time.time() - t0 < 3:
        resp += p.read(p.in_waiting or 1)
        if b"raw REPL" in resp or b">" in resp:
            break
    if b"raw REPL" not in resp and b">" not in resp:
        p.close()
        raise RuntimeError("La Pico no entró en modo de carga. Desenchufá el USB y probá de nuevo.")

    datos = PROGRAMA.encode("utf-8")
    partes = ["f = open('main.py', 'wb')\n"]
    for i in range(0, len(datos), 180):
        partes.append(f"f.write({datos[i:i + 180]!r})\n")
    partes.append("f.close()\nprint('E:GUARDADO')\n")
    carga = "".join(partes).encode("utf-8")

    for i in range(0, len(carga), 128):
        p.write(carga[i:i + 128])
        p.flush()
        time.sleep(0.005)
        if p.in_waiting:
            p.read(p.in_waiting)
    p.write(b"\x04")

    guardado = False
    t0 = time.time()
    while time.time() - t0 < 15:
        linea = p.readline().decode("utf-8", errors="ignore").strip()
        if "E:GUARDADO" in linea:
            guardado = True
            break
    if not guardado:
        p.close()
        raise RuntimeError("No pude guardar main.py en la Pico.")

    # sale de Raw REPL y reinicia para arrancar main.py
    p.write(b"\x02")
    time.sleep(0.15)
    p.reset_input_buffer()
    p.write(b"\x04")

    listo = False
    t0 = time.time()
    while time.time() - t0 < 12:
        linea = p.readline().decode("utf-8", errors="ignore").strip()
        if "E:LISTO" in linea:
            listo = True
            break
    if not listo:
        p.close()
        raise RuntimeError("Guardé el programa, pero la Pico no respondió al reiniciar.")

    pico = p
    estado["conectado"] = True
    estado["puerto"] = puerto
    estado["ultimo_evento"] = f"Conectado en {puerto} y guardado para usar con batería"
    threading.Thread(target=lector_serial, daemon=True).start()
    iniciar_microfono()


def lector_serial():
    while corriendo and estado["conectado"] and pico:
        try:
            linea = pico.readline().decode("utf-8", errors="ignore").strip()
        except Exception:
            estado["conectado"] = False
            estado["ultimo_evento"] = "Eco se desconectó"
            break
        if not linea:
            continue
        if linea == "E:OK":
            ok_audio.set()
        elif linea == "E:FIN_AUDIO":
            fin_audio.set()
        elif linea == "E:OSCURO:1":
            estado["oscuro"] = True
            estado["ultimo_evento"] = "Poca luz: Eco se durmió"
        elif linea == "E:OSCURO:0":
            estado["oscuro"] = False
            estado["ultimo_evento"] = "Hay luz: Eco se despertó"
        elif linea == "E:SACUDIDA":
            estado["ultimo_evento"] = "Se asustó porque lo sacudieron"
        elif linea == "E:CARINO":
            estado["ultimo_evento"] = "Le hiciste cariños"
        elif linea == "E:VOMITO":
            estado["ultimo_evento"] = "Demasiados cariños seguidos"
        elif linea == "E:PELOTA":
            estado["ultimo_evento"] = "Jugó a la pelota"
        elif linea == "E:BAILE":
            estado["ultimo_evento"] = "Hizo el baile Scooba"
        elif linea in ("E:BTN1_DOWN", "E:BTN1_UP", "E:BTN1_TIMEOUT"):
            cola_eventos.put(linea)


def buscar_microfono():
    # evita elegir mezcla estereo o entradas virtuales de Windows
    excluir = ("mezcla", "stereo mix", "loopback", "wave", "asignador", "mapper")
    claves = ("mic", "matriz", "array")
    dispositivos = sd.query_devices()
    for idx, d in enumerate(dispositivos):
        if d["max_input_channels"] <= 0:
            continue
        nombre = d["name"].lower()
        if any(e in nombre for e in excluir):
            continue
        if any(c in nombre for c in claves):
            try:
                sd.check_input_settings(device=idx, samplerate=16000, channels=1, dtype="float32")
                return idx
            except Exception:
                continue
    return None


def callback_audio(indata, frames, tiempo_info, status):
    if estado["grabando"]:
        trozos_audio.append(indata.copy())


def iniciar_microfono():
    global stream_audio
    if stream_audio is not None:
        return
    try:
        mic_id = buscar_microfono()
        stream_audio = sd.InputStream(device=mic_id, samplerate=16000, channels=1, dtype="float32", callback=callback_audio)
        stream_audio.start()
    except Exception as e:
        print("Aviso micrófono:", e)


def obtener_whisper():
    global modelo_whisper
    if modelo_whisper is None:
        modelo_whisper = WhisperModel("base", device="cpu", compute_type="int8")
    return modelo_whisper


def hilo_botones():
    global inicio_grab
    while corriendo:
        try:
            ev = cola_eventos.get(timeout=0.5)
        except queue.Empty:
            if estado["grabando"] and (time.time() - inicio_grab) > 16.0:
                estado["grabando"] = False
                trozos_audio.clear()
            continue

        if ev == "E:BTN1_DOWN" and not estado["grabando"] and not estado["hablando"]:
            trozos_audio.clear()
            estado["grabando"] = True
            inicio_grab = time.time()
            estado["ultimo_evento"] = "Escuchando tu voz..."

        elif ev == "E:BTN1_TIMEOUT":
            estado["grabando"] = False
            trozos_audio.clear()
            estado["ultimo_evento"] = "Se agotó el tiempo de escucha"

        elif ev == "E:BTN1_UP" and estado["grabando"]:
            estado["grabando"] = False
            datos = list(trozos_audio)
            trozos_audio.clear()
            if not datos:
                enviar_pico("CARA:TIERNO")
                continue
            audio = np.concatenate(datos, axis=0).flatten()
            if len(audio) < 4800:
                enviar_pico("CARA:TIERNO")
                continue
            estado["ultimo_evento"] = "Entendiendo lo que dijiste..."
            try:
                seg, _ = obtener_whisper().transcribe(audio, language="es", beam_size=1)
                pregunta = " ".join(s.text for s in seg).strip()
                if not pregunta:
                    estado["ultimo_evento"] = "No escuché nada, probá de nuevo"
                    enviar_pico("CARA:TIERNO")
                    continue
                estado["ultimo_evento"] = "Pensando respuesta..."
                explicacion, cara = preguntar_ia(pregunta)
                estado["ultimo_evento"] = "Respondiendo por voz"
                hablar_en_eco(explicacion, cara)
                estado["ultimo_evento"] = "Listo"
            except Exception as e:
                estado["ultimo_evento"] = f"Error: {e}"
                enviar_pico("CARA:TIERNO")


@app.route("/")
def inicio():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/api/estado")
def api_estado():
    with candado_datos:
        return jsonify({
            "estado": estado,
            "historial": historial,
            "calendario": sorted(calendario, key=lambda x: x.get("fecha", "")),
        })


@app.route("/api/conectar", methods=["POST"])
def api_conectar():
    try:
        conectar_y_guardar_pico()
        return jsonify({"ok": True, "mensaje": estado["ultimo_evento"]})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/api/auto_luz", methods=["POST"])
def api_auto_luz():
    activo = bool((request.json or {}).get("activo", True))
    estado["auto_luz"] = activo
    enviar_pico("AUTO_LUZ:1" if activo else "AUTO_LUZ:0")
    return jsonify({"ok": True, "auto_luz": activo})


@app.route("/api/chat", methods=["POST"])
def api_chat():
    body = request.json or {}
    texto = (body.get("mensaje") or "").strip()
    en_voz_alta = bool(body.get("hablar", False))
    if not texto:
        return jsonify({"ok": False, "error": "Escribí una pregunta primero."}), 400
    try:
        explicacion, cara = preguntar_ia(texto)
        if en_voz_alta and estado["conectado"]:
            threading.Thread(target=hablar_en_eco, args=(explicacion, cara), daemon=True).start()
        return jsonify({"ok": True, "explicacion": explicacion, "cara": cara})
    except Exception as e:
        return jsonify({"ok": False, "error": f"No pude conectar con Ollama ({e}). Revisá que esté abierto."}), 500


@app.route("/api/historial/borrar", methods=["POST"])
def api_borrar_historial():
    with candado_datos:
        historial.clear()
        guardar_json(ARCHIVO_HISTORIAL, historial)
    return jsonify({"ok": True})


@app.route("/api/calendario", methods=["POST"])
def api_agregar_prueba():
    body = request.json or {}
    materia = (body.get("materia") or "").strip()
    temas = (body.get("temas") or "").strip()
    fecha = (body.get("fecha") or "").strip()
    if not materia or not temas or not fecha:
        return jsonify({"ok": False, "error": "Completá materia, temas y fecha."}), 400
    nueva = {
        "id": str(int(time.time() * 1000)),
        "materia": materia,
        "temas": temas,
        "fecha": fecha,
        "plan": "",
    }
    with candado_datos:
        calendario.append(nueva)
        guardar_json(ARCHIVO_CALENDARIO, calendario)
    return jsonify({"ok": True, "prueba": nueva})


@app.route("/api/calendario/<item_id>", methods=["DELETE"])
def api_borrar_prueba(item_id):
    with candado_datos:
        calendario[:] = [c for c in calendario if c.get("id") != item_id]
        guardar_json(ARCHIVO_CALENDARIO, calendario)
    return jsonify({"ok": True})


@app.route("/api/calendario/<item_id>/plan", methods=["POST"])
def api_plan_prueba(item_id):
    prueba = next((c for c in calendario if c.get("id") == item_id), None)
    if not prueba:
        return jsonify({"ok": False, "error": "No encontré esa prueba."}), 404
    try:
        plan = generar_plan_estudio(prueba)
        with candado_datos:
            prueba["plan"] = plan
            guardar_json(ARCHIVO_CALENDARIO, calendario)
        return jsonify({"ok": True, "plan": plan})
    except Exception as e:
        return jsonify({"ok": False, "error": f"No pude armar el plan ({e}). Revisá que Ollama esté abierto."}), 500


if __name__ == "__main__":
    threading.Thread(target=hilo_botones, daemon=True).start()
    threading.Thread(target=lambda: conectar_y_guardar_pico() if buscar_pico() else None, daemon=True).start()
    threading.Timer(1.0, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    print("Web de ECO abierta en http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)