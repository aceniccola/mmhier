"""Egocentric tasks with surprising, action-caused events, in the MMBench2 layout
via egomaze.py's writer (the dual-loss test, NOTEBOOK D1). Frames 64x64 RGB,
upsampled to the loader's 224 (models read 64x64, --pixel_latents 3).
  doom     ViZDoom deathmatch (monsters, weapons, pickups), first person, 8 buttons
           as multi-hot dims 0-7 (108 combinations), 4 tics per step.
  crafter  Crafter (Hafner 2021), agent-centered view + inventory, 17 actions:
           dims 0-15 one-hot, noop all zeros.
  crafters / crafterd  (T1, the reward + distractor test) Crafter squeezed to 48 rows
           under a 16-row band of Doom footage (rows 24-40 of the 64x64 Doom view,
           from src/data/doom: `surprise.py band SPLIT` writes the bank first; val
           episodes draw from val footage). crafters: one still frame per episode
           (the control); crafterd: the footage plays, one frame per step,
           unrelated to the agent (the distractor). crafterxs / crafterxd: no band; the
           whole 64x64 Doom frame blended in at 40% (still / playing). crafters32 / crafterd32: a 32-row
           band (rows 16-48), Crafter squeezed to 32 rows. Generate with PYTHONHASHSEED=0:
           then a seed gives the same Crafter episode (and band offset) in every
           variant, so val sets pair across still / video. Both store Crafter's reward and
           in "obs" the task variables after the 3 event flags: the 16 inventory
           counts (sorted names, INV) and the player position (2). craftere: crafters (still band)
           plus hidden-cause events, each a whole-frame tint for one frame (EVENTS_E):
           A+ / A-: 6 frames after make_wood_pickaxe / make_wood_sword (red / blue);
           P+ / P-: every 16 frames at a random phase / that phase + 8 (green / yellow);
           W: every wake-up (the agent sleeps whenever energy < 9, p 0.05 a step).
           A+, P+ and every W pay +1 (Crafter pays only the first W); A-, P- pay 0.
           Their onset flags follow the task variables in "obs" (dims 21-25).
           crafterc: the same with the A/P events replaced by cue events (EVENTS_C): S± / B±, a
           one-frame corner cue (2x2 / 6x6 px; + yellow, - cyan, p 1/48 a frame each) that
           tints the next frame (red / blue, the same for + and -); S+, B+, W pay +1.
           W too is a visible-cue event: sleep darkens only the map, and energy shows 9 in
           the inventory one frame before every wake-up.
           crafterl: crafterc with the consequence DELAY_L frames after the cue instead of one, so the tint
           needs the cue's size held for DELAY_L frames and the reward its sign (still inside a 24-frame window).
The policies depend on the frame (aim and shoot at a visible monster; strike what
is faced), with 30% random actions, so the next action is predictable from the
state but not trivially. Episodes end at death or 512 steps.
val/TASK.pt "obs" holds per-frame event flags (the surprise ground truth):
  doom: took damage, killed, picked up (health/armor/ammo up), fired
  crafter: took damage, inventory changed, achievement unlocked
  python bench/surprise.py doom --out src/data/doom --split train --episodes 400 --workers 4
"""
import functools
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

EP_LEN = 512
BAND = 16  # distractor rows on top of the 64x64 frame
DOOM = os.path.join(os.path.dirname(__file__), "..", "src", "data", "doom")
INV = ("coal", "diamond", "drink", "energy", "food", "health", "iron", "iron_pickaxe", "iron_sword", "sapling",
       "stone", "stone_pickaxe", "stone_sword", "wood", "wood_pickaxe", "wood_sword")
MONSTERS = {"Zombieman", "ShotgunGuy", "ChaingunGuy", "DoomImp", "Demon", "Spectre", "LostSoul", "Cacodemon",
            "HellKnight", "BaronOfHell", "Revenant", "Fatso", "Arachnotron", "MarineChainsawVzd"}


def to224(obs):  # list of (H,W,3) uint8 -> (T,3,224,224) uint8 via 64x64
    x = torch.from_numpy(np.stack(obs)).permute(0, 3, 1, 2).float()
    x = F.interpolate(F.interpolate(x, size=64, mode="area"), size=224, mode="bilinear", align_corners=False)
    return x.round().clamp(0, 255).byte().numpy()


def band_bank(split, rows=BAND):  # Doom footage strips (n,rows,64,3) uint8, the middle rows -> doom/band[ROWS]_SPLIT.npy
    src = os.path.join(DOOM, f"{split}-shards", "doom")
    out = []
    for name in sorted(json.load(open(os.path.join(src, "doom_index.json")))):
        f = torch.load(os.path.join(src, name), weights_only=False)["frames"]
        for i in range(0, len(f), 512):
            x = F.interpolate(f[i:i + 512].float(), size=64, mode="area")[:, :, 32 - rows // 2:32 + rows // 2]
            out.append(x.round().byte().permute(0, 2, 3, 1).numpy())
        del f
    np.save(os.path.join(DOOM, f"band{'' if rows == BAND else rows}_{split}.npy"), np.concatenate(out))


def blend(obs, frames, alpha=0.4):  # (1-alpha) Crafter + alpha Doom over the whole 64x64 frame -> (T,3,224,224) uint8
    x = F.interpolate(torch.from_numpy(np.stack(obs)).permute(0, 3, 1, 2).float(), size=64, mode="area")
    d = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float()
    d = ((d - d.mean((1, 2, 3), keepdim=True)) / (d.std((1, 2, 3), keepdim=True) + 1) * 64 + 128).clamp(0, 255)  # Doom is dark: stretch
    x = (1 - alpha) * x + alpha * d
    return F.interpolate(x, size=224, mode="bilinear", align_corners=False).round().clamp(0, 255).byte().numpy()


def compose(obs, strips):  # Crafter (T,64,64,3) squeezed under the band (T,rows,64,3) -> (T,3,224,224) uint8
    x = F.interpolate(torch.from_numpy(np.stack(obs)).permute(0, 3, 1, 2).float(), size=(64 - strips.shape[1], 64),
                      mode="area")
    x = torch.cat([torch.from_numpy(np.ascontiguousarray(strips)).permute(0, 3, 1, 2).float(), x], 2)
    return F.interpolate(x, size=224, mode="bilinear", align_corners=False).round().clamp(0, 255).byte().numpy()


def doom(seed):
    import vizdoom as vzd
    B = vzd.Button
    g = vzd.DoomGame()
    g.load_config(vzd.scenarios_path + "/deathmatch.cfg")
    g.set_available_buttons([B.MOVE_FORWARD, B.MOVE_BACKWARD, B.TURN_LEFT, B.TURN_RIGHT,
                             B.MOVE_LEFT, B.MOVE_RIGHT, B.ATTACK, B.SELECT_NEXT_WEAPON])
    g.set_available_game_variables([vzd.GameVariable.HEALTH, vzd.GameVariable.ARMOR,
                                    vzd.GameVariable.KILLCOUNT, vzd.GameVariable.SELECTED_WEAPON_AMMO])
    g.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
    g.set_render_screen_flashes(True)  # the red damage / yellow pickup flash: visible surprise
    g.set_labels_buffer_enabled(True)
    g.set_window_visible(False)
    g.set_seed(int(seed) % 2**31)
    g.init()
    rng = np.random.default_rng(seed)
    obs, acts, ev = [], [np.zeros(8, np.float32)], [np.zeros(4, np.float32)]
    a, hold, prev = np.zeros(8, np.float32), 0, None
    while len(obs) < EP_LEN and not g.is_episode_finished():
        s = g.get_state()
        obs.append(s.screen_buffer.transpose(1, 2, 0))
        v = s.game_variables
        if prev is not None:
            ev.append(np.array([v[0] < prev[0], v[2] > prev[2], v[0] > prev[0] or v[1] > prev[1] or v[3] > prev[3],
                                v[3] < prev[3]], np.float32))
        prev = v
        if len(obs) == EP_LEN:
            break
        mon = [lb for lb in s.labels if lb.object_name in MONSTERS]
        if hold <= 0:
            if rng.random() < 0.3:  # random combination held a few steps
                a = np.zeros(8, np.float32)
                for i, j in ((0, 1), (2, 3), (4, 5)):
                    k = rng.integers(3)
                    if k < 2:
                        a[i + k] = 1
                a[6], a[7] = rng.random() < 0.3, rng.random() < 0.05
                hold = rng.geometric(0.3)
            elif mon:  # aim at the nearest-to-center monster, shoot when on it
                dx = min((lb.x + lb.width / 2 - 80 for lb in mon), key=abs)
                a = np.zeros(8, np.float32)
                a[2], a[3], a[6] = dx < -6, dx > 6, abs(dx) < 12
                hold = 1
            else:  # wander: forward, turning now and then
                a = np.zeros(8, np.float32)
                a[0] = 1
                a[2 + rng.integers(2)] = rng.random() < 0.3
                hold = rng.geometric(0.25)
        hold -= 1
        g.make_action([int(x) for x in a], 4)
        acts.append(a.copy())
    g.close()
    n = len(obs)
    return to224(obs), np.stack(acts[:n]), np.stack(ev[:n])


def _det_balance(orig):  # Crafter keeps a chunk's objects in a set and despawns creatures[randint]:
    # the pick depends on memory addresses, so episodes drift with process history. Sort by position.
    return functools.wraps(orig)(lambda self, chunk, objs, *a: orig(self, chunk, sorted(objs, key=lambda o: tuple(o.pos)), *a))


EVENTS_E = ("A+", "A-", "P+", "P-", "W")
TINT = {"A+": (1, .35, .35), "A-": (.35, .35, 1), "P+": (.35, 1, .35), "P-": (1, 1, .35),
        "S+": (1, .35, .35), "S-": (1, .35, .35), "B+": (.35, .35, 1), "B-": (.35, .35, 1)}
# crafterc: a one-frame corner cue (Small 2x2 / Big 6x6 px of the 64x64 frame; + yellow, - cyan) tints the next
# frame; only + pays. Same consequence for + and -: the cue color and the reward are the only difference.
EVENTS_C = ("S+", "S-", "B+", "B-", "W")
CUE = {"S": (slice(1, 3), slice(60, 62)), "B": (slice(1, 7), slice(1, 7))}
CUE_RGB = {"+": (255, 255, 0), "-": (0, 255, 255)}
DELAY_L = 8  # crafterl: cue -> tint / reward delay in frames (crafterc: 1)


def _script(env, rng, inv, a, hold, sleepy, p_rand=0.3):  # the frame-dependent Crafter policy -> (action, hold)
    p = env._player
    tx, ty = p.pos + p.facing
    mat, obj = env._world[tx, ty]
    if rng.random() < p_rand:
        a = int(rng.integers(17))
    elif sleepy and inv["energy"] < 9 and rng.random() < 0.05:
        a = 6  # sleep: many wake-ups
    elif obj is not None or mat in ("tree", "stone", "coal", "iron", "diamond", "water"):
        a = 5  # do: collect, drink, attack
    elif rng.random() < 0.15:
        a = int(rng.integers(6, 17))  # sleep / place / make (no effect unless possible)
    else:
        if hold <= 0 or mat not in ("grass", "sand", "path"):
            a, hold = int(rng.integers(1, 5)), rng.geometric(0.2)
        hold -= 1
    return a, hold


# craftera (direction 3, ARCHITECTURES §T): rule events. Rule = (action, faced material) -> the frame that action
# writes is tinted in the rule's color, +pays reward. Pretraining has the R rules (178-914 per 17k frames under the
# script); the new env (HELD=1) adds the H rules, on water, which the script rarely tries (40 / 28 per 17k): new
# causes, familiar effects. H1: a rule action (sleep) on a new material, R3's color; H2: an action no R rule uses.
# Noisy TV: noop (action 0) puts a fresh random frame of Doom footage in the band; other actions keep it still.
RULES = {"R1": (5, "stone", (1, .35, .35), 1), "R2": (5, "tree", (.35, .35, 1), 0),
         "R3": (6, "grass", (.35, 1, .35), 1), "R4": (5, "water", (1, 1, .35), 0),
         "H1": (6, "water", (.35, 1, .35), 1), "H2": (14, "water", (1, .35, .35), 1)}
RULES_R = tuple(n for n in RULES if n[0] == "R")
# X19 (HELD=2 only): world-edit rules, no tint; the game renders the result and it persists. Fire only on an empty tile.
# H3 dig: 14 facing sand -> the tile becomes water. H4 copy: 14 facing stone -> it becomes the material behind the agent.
# Their flag is 1 + the facing index (FACES), so the analysis can key on it; every other flag is 0/1.
WORLD_RULES = {"H3": (14, "sand", 1), "H4": (14, "stone", 1)}
FACES = ((-1, 0), (1, 0), (0, -1), (0, 1))
EVENTS_A = tuple(RULES) + ("TV",) + tuple(WORLD_RULES)  # per-frame flags after the task variables (obs dims 21-)


def held_rules():  # the new env's rules: HELD=2 adds the world-edit rules (X19)
    return tuple(RULES) + (tuple(WORLD_RULES) if os.environ.get("HELD") == "2" else ())


def craftera_ep(seed, bank, rules=RULES_R, policy=None, p_rand=0.5, p_try=0.0, p_world=0.0):
    """One craftera episode, rendered frame by frame. policy(frames, acts, a, mat, env) -> action overrides the scripted
    action a, given the 224 frames and 16-d actions so far (acts[k] wrote frames[k]), the faced material and the env. p_try: facing anything but
    grass, take a uniform random action with this probability (val sets: enough H events to measure). p_world (X19 val
    sets): facing an active world-edit rule's material, take that rule's action with this probability."""
    import crafter
    if not hasattr(crafter.Env._balance_object, "__wrapped__"):
        crafter.Env._balance_object = _det_balance(crafter.Env._balance_object)
    env = crafter.Env(size=64, seed=int(seed) % 2**31)
    rng = np.random.default_rng(seed)
    bank = np.load(bank, mmap_mode="r")
    b = int(rng.integers(len(bank)))
    frames = [compose(env.reset()[None], bank[b:b + 1])[0]]
    acts, ev, fl, rew = [np.zeros(16, np.float32)], [np.zeros(3, np.float32)], [np.zeros(len(EVENTS_A), np.float32)], [0.0]
    inv, ach, sa, hold = dict(env._player.inventory), set(), 1, 0
    tv = [[inv[k] for k in INV] + list(env._player.pos)]
    for _ in range(EP_LEN - 1):
        sa, hold = _script(env, rng, inv, sa, hold, True, p_rand)
        tx, ty = env._player.pos + env._player.facing
        if p_try and env._world[tx, ty][0] != "grass" and rng.random() < p_try:
            sa = int(rng.integers(17))
        mat = env._world[tx, ty][0]
        wr = [WORLD_RULES[n][0] for n in rules if n in WORLD_RULES and WORLD_RULES[n][1] == mat]
        if p_world and wr and rng.random() < p_world:
            sa = wr[0]
        a = sa if policy is None else int(policy(frames, acts, sa, mat, env))
        fired = [n for n in rules if n in RULES and RULES[n][:2] == (a, mat)]
        wfired = [n for n in rules if n in WORLD_RULES and WORLD_RULES[n][:2] == (a, mat) and env._world[tx, ty][1] is None]
        face = FACES.index(tuple(int(v) for v in env._player.facing))
        for n in wfired[:]:  # edit the world before the step renders it; flag only a visible change
            new_mat = "water" if n == "H3" else env._world[env._player.pos - env._player.facing][0]
            if new_mat in (None, mat):
                wfired.remove(n)
            else:
                env._world[tx, ty] = new_mat
        o, r, done, info = env.step(a)
        r += sum(WORLD_RULES[n][2] for n in wfired)
        if a == 0:
            b = int(rng.integers(len(bank)))
        o = o.astype(np.float32)
        for n in fired:
            o = o * np.array(RULES[n][2], np.float32)
            r += RULES[n][3]
        frames.append(compose(o.round().astype(np.uint8)[None], bank[b:b + 1])[0])
        fl.append(np.array([n in fired for n in RULES] + [a == 0] + [1 + face if n in wfired else 0 for n in WORLD_RULES],
                           np.float32))
        rew.append(r)
        tv.append([info["inventory"][k] for k in INV] + list(env._player.pos))
        av = np.zeros(16, np.float32)
        if a:
            av[a - 1] = 1
        acts.append(av)
        new_ach = {k for k, c in info["achievements"].items() if c} - ach
        ach |= new_ach
        ninv = info["inventory"]
        ev.append(np.array([ninv["health"] < inv["health"],
                            any(ninv[k] != inv[k] for k in ninv if k not in ("health", "food", "drink", "energy")),
                            bool(new_ach)], np.float32))
        inv = dict(ninv)
        if done:
            break
    flags = np.concatenate([np.stack(ev), np.array(tv, np.float32), np.stack(fl)], 1)
    return np.stack(frames), np.stack(acts), flags, np.array(rew, np.float32)

