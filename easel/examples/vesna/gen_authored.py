"""Vesna, authored portrait. Hero-art recipe: every form is a hand-written Bezier; lights and shadows are painted shapes; lines are deliberate and thin."""
import json, re
ops = []
def op(t, **k): ops.append(dict(op=t, **k))
def pts(s):
    ts = re.findall(r"[MLCQZ]|-?\d*\.?\d+", s); i = 0; out = []; cur = (0, 0)
    def pair():
        nonlocal i
        q = (float(ts[i]), float(ts[i + 1])); i += 2; return q
    while i < len(ts):
        c = ts[i]; i += 1
        if c in "ML": cur = pair(); out.append([round(cur[0], 2), round(cur[1], 2)])
        elif c == "C":
            a, b, e = pair(), pair(), pair(); p0 = cur
            for k in range(1, 25):
                t = k / 24; u = 1 - t; out.append([round(u ** 3 * p0[0] + 3 * u * u * t * a[0] + 3 * u * t * t * b[0] + t ** 3 * e[0], 2), round(u ** 3 * p0[1] + 3 * u * u * t * a[1] + 3 * u * t * t * b[1] + t ** 3 * e[1], 2)])
            cur = e
    return out
L = "art"
def use(n):
    global L
    L = n; op("layer", name=n, kind="vector")
def S(i, d, c, line=None, w=1.4, o=1): op("shape", layer=L, id=i, shape={"type": "poly", "points": pts(d)}, fill=c, line=w if line else None, line_color=line or "ink", opacity=o)
def E(i, c, r, col, o=1): op("shape", layer=L, id=i, shape={"type": "ellipse", "c": c, "r": r}, fill=col, line=None, opacity=o)
def K(i, d, c, w=1.2, o=1): op("stroke", layer=L, id=i, gesture={"g": "points", "points": pts(d), "smooth": False, "tremor": 0, "pressure": "even", "speed": "even"}, color=c, weight=w, taper=[.08, .15], opacity=o)
pal = {"ink": "#2a1b2e", "hair": "#7f2654", "hairshadow": "#4f1740", "hairmid": "#a23c70", "hairlit": "#cf6a94", "hairshine": "#f0a8c2", "skin": "#fadfcc", "skinlight": "#fff0e2", "skinshadow": "#e4a596", "blush": "#ef8a96", "lip": "#cf5c74", "white": "#fffaf5",
       "jade": "#2fa37a", "jadedeep": "#0f5a4a", "jadelight": "#a6f0c8", "gown": "#2a2546", "gownlight": "#433a68", "gownshadow": "#171330", "gold": "#e0b24f", "goldlight": "#ffe29a", "city1": "#2c2554", "city2": "#17132f", "win": "#ffd27a"}
stops = [(0, (29, 27, 68)), (.34, (78, 45, 104)), (.66, (165, 66, 113)), (1, (242, 142, 100))]
def sky(t):
    for (a, c0), (b, c1) in zip(stops, stops[1:]):
        if t <= b:
            u = (t - a) / (b - a); return "#%02x%02x%02x" % tuple(int(round(x + (y - x) * u)) for x, y in zip(c0, c1))
pal.update({f"s{i}": sky(i / 89) for i in range(90)})
op("palette", colors=pal); op("weights", outer=2.0, inner=1.2, detail=.8, hair=.6)
op("plan", values={"light": .84, "half": .5, "dark": .2}, focal=[352, 322], notes="Vesna, adult woman, age 29. Dusk over the city, wine-rose hair, jade eyes, one-shoulder evening dress.")
op("construct_head", name="vesna", at=[352, 312], h=262, view="3q", turn=-8, style="anime", type="heroine")
use("background")
for i in range(90): op("shape", layer=L, id=f"sky{i}", shape={"type": "rect", "xywh": [0, i * 7.2 - .6, 720, 8.2]}, fill=f"s{i}", line=None)
op("shape", layer=L, id="skybase", shape={"type": "rect", "xywh": [0, 640, 720, 260]}, fill="s89", line=None)
op("glow", layer=L, id="dusk", at=[120, 620], r=330, color="s80", opacity=.5, rings=44, squash=.75)
import random; r = random.Random(11); x = -10; n = 0
while x < 740:
    w = r.randint(36, 74); t = r.randint(560, 690); op("shape", layer=L, id=f"far{n}", shape={"type": "rect", "xywh": [x, t, w, 900 - t]}, fill="city1", line=None); x += w; n += 1
x = -14; n = 0
while x < 740:
    w = r.randint(56, 104); t = r.randint(690, 800); op("shape", layer=L, id=f"near{n}", shape={"type": "rect", "xywh": [x, t, w, 900 - t]}, fill="city2", line=None)
    for yy in range(t + 12, 890, 22):
        for xx in range(x + 9, x + w - 8, 17):
            if r.random() < .4: op("shape", layer=L, id=f"w{n}_{yy}_{xx}", shape={"type": "rect", "xywh": [xx, yy, 7, 11]}, fill="win", line=None)
    x += w; n += 1
use("hair_behind")
S("hair_silhouette", "M 254 214 C 294 150 398 150 456 212 C 500 260 490 340 492 400 C 494 472 480 548 516 618 C 544 674 604 690 660 672 C 616 734 532 722 486 672 C 498 744 548 804 612 826 C 528 840 452 778 432 700 C 424 770 436 846 476 900 L 246 900 C 236 826 208 764 194 696 C 156 730 104 730 62 700 C 124 698 166 644 186 574 C 212 480 228 354 254 214 Z", "hair", "ink", 2.0)
S("back_shadow", "M 268 330 C 232 430 214 540 232 640 C 244 712 244 806 230 900 L 306 900 C 312 806 296 700 278 620 C 260 530 264 420 298 350 Z", "hairshadow")
S("wind_lock", "M 462 360 C 474 452 482 530 516 600 C 548 650 604 668 660 672 C 596 700 532 678 492 628 C 456 560 448 450 462 360 Z", "hairmid")
S("left_wind", "M 234 470 C 224 556 196 642 124 686 C 164 660 206 628 226 574 C 240 536 240 500 234 470 Z", "hairmid")
use("figure")
S("neck_shoulders", "M 312 412 C 318 454 306 474 280 484 C 240 494 200 500 178 530 C 158 560 150 620 146 672 C 140 760 132 840 130 900 L 590 900 C 586 830 580 760 574 690 C 568 620 556 560 520 528 C 494 508 442 498 416 480 C 402 468 398 444 400 412 Z", "skin", "ink", 1.7)
S("neck_shadow", "M 312 416 C 346 436 372 438 400 416 L 402 462 C 384 476 362 490 346 508 C 340 474 322 468 314 452 Z", "skinshadow")
S("shoulder_light", "M 252 494 C 280 496 300 510 310 528 C 272 516 226 512 200 532 C 212 508 232 500 252 494 Z", "skinlight")
S("arm_shadow", "M 170 560 C 156 610 152 680 148 750 C 144 810 138 860 136 900 L 158 900 C 160 830 166 760 172 700 C 176 650 178 600 170 560 Z", "skinshadow", o=.75)
S("right_arm_shadow", "M 538 600 C 558 660 566 750 572 900 L 590 900 C 586 800 580 700 570 640 C 562 600 552 575 538 600 Z", "skinshadow", o=.75)
K("clavicle_l", "M 276 496 C 300 498 316 508 334 516", "skinshadow", 2.0); K("clavicle_r", "M 366 516 C 392 498 420 500 448 512", "skinshadow", 1.7)
use("gown")
neck = "M 186 668 C 226 628 274 632 318 654 C 346 668 368 664 396 640 C 440 600 482 552 516 524"
S("gown", neck + " C 544 548 556 600 556 660 C 554 730 540 800 546 900 L 182 900 C 196 830 204 750 186 668 Z", "gown", "ink", 1.7)
S("gown_light", "M 200 676 C 236 646 272 648 312 668 C 300 702 268 738 238 756 C 234 806 232 856 236 900 L 192 900 C 204 830 212 750 200 676 Z", "gownlight")
S("gown_shadow", "M 446 618 C 480 586 504 560 516 540 C 540 566 548 610 546 660 C 544 730 532 800 540 900 L 462 900 C 470 820 490 760 474 700 C 466 668 452 642 446 618 Z", "gownshadow")
K("gown_trim", neck, "gold", 3.0); K("gown_trim_l", neck, "goldlight", 1.0, .8)
K("bust_seam", "M 232 736 C 264 762 318 762 352 730", "gownshadow", 1.3, .7); K("bust_seam2", "M 362 730 C 396 752 440 746 468 716", "gownlight", 1.1, .5)
K("waist_l", "M 250 860 C 290 874 330 876 372 866", "gownlight", 1.2, .5)
use("face")
S("ear", "M 442 312 C 466 298 474 318 466 344 C 460 362 448 372 436 358 Z", "skin", "skinshadow", 1.2)
K("ear_inner", "M 450 324 C 462 318 462 336 452 340", "skinshadow", 1.6)
S("face", "M 264 252 C 280 206 326 192 370 202 C 420 208 452 246 452 294 C 452 340 434 372 416 396 C 398 420 372 444 350 448 C 328 442 298 418 282 394 C 262 368 250 332 252 298 C 252 276 256 262 264 252 Z", "skin", "skinline" if False else "ink", 1.7)
S("face_shadow", "M 426 254 C 452 296 438 346 420 370 C 408 394 384 420 350 448 C 380 442 410 416 426 394 C 454 358 462 298 444 262 Z", "skinshadow")
S("cheek_light", "M 268 286 C 284 250 312 234 342 238 C 320 276 310 304 316 338 C 292 344 274 334 264 312 Z", "skinlight", o=.6)
for i in range(6):
    E(f"blush_l{i}", [288, 360], [24 - i * 3, 9 - i], "blush", .05); E(f"blush_r{i}", [414, 358], [19 - i * 2.4, 7 - i * .8], "blush", .045)
S("brow_l", "M 268 292 C 286 280 310 279 330 290 C 310 286 290 287 269 296 Z", "hairmid"); S("brow_r", "M 376 290 C 394 278 418 281 432 294 C 410 286 392 286 376 294 Z", "hairmid")
for nm, d, x, y, rx, ry in (("l", "M 268 326 C 284 306 308 304 330 322 C 314 346 288 350 273 334 Z", 300, 326, 16, 22), ("r", "M 376 321 C 392 305 416 307 432 324 C 416 343 395 344 380 333 Z", 405, 324, 14, 20)):
    S("eye_" + nm, d, "white")
    op("shape", layer=L, id="iris_" + nm, shape={"type": "intersection", "of": [{"type": "ellipse", "c": [x, y], "r": [rx, ry]}, {"type": "ref", "id": "eye_" + nm}]}, fill="jade", line=None)
    op("shape", layer=L, id="iris_top_" + nm, shape={"type": "intersection", "of": [{"type": "ellipse", "c": [x, y - 10], "r": [rx + 1, ry * .72]}, {"type": "ref", "id": "eye_" + nm}]}, fill="jadedeep", line=None)
    E("iris_light_" + nm, [x + 2, y + 11], [rx * .62, 5], "jadelight"); E("pupil_" + nm, [x, y - 1], [5.2, 12.5], "ink"); E("spark_" + nm, [x - 5, y - 9], [4.2, 5.2], "white"); E("spark2_" + nm, [x + 6, y + 7], [1.8, 2.3], "white")
S("lash_l", "M 260 316 C 282 312 298 292 322 310 L 334 324 C 310 310 290 310 272 330 C 268 325 264 320 260 316 Z", "ink")
S("lash_r", "M 373 322 C 388 304 408 300 430 312 L 441 308 L 435 320 L 430 327 C 412 310 394 312 373 326 Z", "ink")
K("lower_l", "M 275 338 C 292 349 312 344 325 331", "skinshadow", 1.1); K("lower_r", "M 382 334 C 397 343 416 341 427 332", "skinshadow", 1.1)
K("lid_l", "M 276 306 C 292 296 312 298 325 307", "skinshadow", 1.0); K("lid_r", "M 382 306 C 396 298 415 300 427 308", "skinshadow", 1.0)
K("lash_tip_l", "M 268 322 L 261 307", "ink", 1.9); K("lash_tip_r", "M 432 320 L 442 314", "ink", 1.6)
S("nose_shade", "M 352 338 C 350 354 352 362 360 368 C 352 372 345 369 345 365 C 350 356 349 346 352 338 Z", "skinshadow")
K("nose_tip", "M 347 370 C 351 373 355 372 358 369", "lip", .9)
S("upper_lip", "M 328 397 C 338 392 344 389 350 392 C 356 389 366 391 376 391 C 362 399 344 402 328 397 Z", "lip", o=.85)
S("lower_lip", "M 333 399 C 348 404 360 399 372 394 C 364 408 344 410 333 399 Z", "blush"); K("smile", "M 328 397 C 344 403 362 399 378 389", "ink", 1.05); K("lip_light", "M 345 405 C 351 407 355 405 360 402", "skinlight", 1.4)
use("hair_front")
S("crown", "M 240 322 C 222 282 238 216 272 194 C 298 166 352 160 388 176 C 428 178 468 220 472 266 C 482 300 470 340 454 364 C 460 306 444 268 412 252 C 374 226 348 234 324 244 C 288 256 272 296 262 334 L 252 362 Z", "hair", "ink", 2.0)
S("crown_light", "M 258 250 C 290 194 344 186 394 206 C 352 200 306 212 278 254 C 266 268 260 284 252 302 C 248 282 250 264 258 250 Z", "hairmid")
S("fringe_l", "M 366 206 C 344 242 338 270 306 292 C 290 302 280 316 272 334 C 270 300 282 272 298 252 C 268 272 254 314 250 356 C 240 316 248 274 268 248 C 294 212 324 200 366 206 Z", "hair", "ink", 1.3)
S("fringe_r", "M 362 204 C 374 240 386 276 424 300 C 408 278 404 260 402 246 C 422 278 442 292 456 318 C 456 276 432 238 404 220 C 388 208 376 204 362 204 Z", "hair", "ink", 1.3)
S("side_l", "M 260 296 C 254 348 268 392 264 434 C 264 474 244 494 234 520 C 244 478 244 456 234 420 C 218 372 230 322 260 296 Z", "hairmid", "ink", 1.5)
S("side_r", "M 452 284 C 452 342 432 376 440 420 C 446 454 476 474 490 486 C 452 476 424 448 422 414 C 420 368 448 332 436 292 Z", "hair", "ink", 1.6)
S("shine_l", "M 326 220 C 312 238 300 254 290 272 C 296 248 308 232 326 220 Z", "hairlit"); S("shine_r", "M 380 220 C 388 242 398 258 412 270 C 400 246 396 230 380 220 Z", "hairlit")
K("sheen", "M 262 246 C 282 218 308 204 334 202", "hairshine", 3.2); K("sheen2", "M 344 202 C 354 201 362 202 372 204", "hairshine", 2.1)
K("strand_l", "M 344 214 C 328 248 304 270 286 292", "hairshadow", 1.1); K("strand_r", "M 392 224 C 400 256 424 280 440 298", "hairshadow", 1.1)
K("side_sheen", "M 245 345 C 236 394 256 422 250 456", "hairlit", 3.0); K("right_sheen", "M 446 338 C 434 372 430 402 444 428", "hairmid", 2.8)
for i, (d, c, w) in enumerate((("M 466 402 C 498 462 536 464 580 450", "hairlit", 1.4), ("M 490 512 C 544 576 600 600 652 576", "hairlit", 1.8), ("M 232 500 C 206 572 170 628 112 672", "hairlit", 1.5))): K(f"wind{i}", d, c, w)
use("jewelry")
K("necklace", "M 308 474 C 316 502 330 530 352 546 C 380 530 402 506 410 480", "gold", 1.5)
S("pendant_frame", "M 352 540 C 359 546 363 552 361 558 C 358 566 348 568 344 560 C 341 553 347 546 352 540 Z", "gold"); S("pendant", "M 352 544 C 357 549 358 554 356 558 C 353 563 348 561 347 557 C 346 553 350 547 352 544 Z", "jadelight"); E("glint", [350, 550], [1.5, 2.3], "white")
E("stud", [456, 352], [3.8, 3.8], "goldlight"); K("earchain", "M 456 355 L 456 378", "gold", 1.3); S("eargem", "M 456 376 L 464 389 L 456 402 L 448 389 Z", "jade", "gold", 1.4)
print("\n".join(json.dumps(o) for o in ops))
