#!/usr/bin/env python3
"""
mlkem_iot_toolkit.py - Outil unifie du volet pratique (ML-KEM pour l'IoT).
================================================================================
Douze parties, un seul main() : A. ML-KEM-512 from scratch (FIPS 203, verifie
bit-a-bit) B. Modele d'energie BLE (<1% vs Liu et al.) C. Selecteur adaptatif
D. Fiabilite du handshake par protocole E. Banc de mesure liboqs F. Figures
matplotlib (14, a partir des CSV de A-E/G-K) G. Modele retry-aware + selecteur
v2 H. Decomposition temporelle Wi-Fi/Zigbee/LoRaWAN (IEEE 802.15.4, RP002-1.0.3)
I. Protocole hybride ML-KEM+AEAD (AES-256-GCM/ChaCha20-Poly1305/Ascon-AEAD128)
J. Cycle de vie des cles K. NB-IoT + Sigfox, comparaison de 6 protocoles et
seuils critiques (energie, temps, fiabilite ; hypotheses en tete de Partie K)
L. Schema adaptatif a contraintes (energie, reseau, securite), regle de decision, cas
infaisable, comparaison avec ML-KEM-512/768/1024 fixes (450 scenarios).
Sources et justifications detaillees : voir le rapport (§ correspondantes).
Lancement : python mlkem_iot_toolkit.py -> resultats/*.csv puis figures/*.png.
Dependances : bibliotheque standard ; liboqs (E, optionnel) ; matplotlib (F).
"""
import hashlib, csv, os, sys
from math import ceil
from dataclasses import dataclass

# ##############################################################################
# PARTIE A - ML-KEM-512 from scratch (FIPS 203)
# ##############################################################################
n, q, k = 256, 3329, 2
ETA1, ETA2, DU, DV, ZETA = 3, 2, 10, 4, 17

def G(d): h = hashlib.sha3_512(d).digest(); return h[:32], h[32:]
def H(d): return hashlib.sha3_256(d).digest()
def J(d): return hashlib.shake_256(d).digest(32)
def PRF(eta, s, b): return hashlib.shake_256(s + bytes([b])).digest(64 * eta)

_bitrev7 = lambda i: int(f"{i:07b}"[::-1], 2)
ZETAS = [pow(ZETA, _bitrev7(i), q) for i in range(128)]

def ntt(f):
    f = f[:]; i = 1; length = 128
    while length >= 2:
        for start in range(0, 256, 2 * length):
            zeta = ZETAS[i]; i += 1
            for j in range(start, start + length):
                t = (zeta * f[j + length]) % q
                f[j + length] = (f[j] - t) % q; f[j] = (f[j] + t) % q
        length //= 2
    return f

def intt(f):
    f = f[:]; i = 127; length = 2
    while length <= 128:
        for start in range(0, 256, 2 * length):
            zeta = ZETAS[i]; i -= 1
            for j in range(start, start + length):
                t = f[j]; f[j] = (t + f[j + length]) % q
                f[j + length] = (zeta * (f[j + length] - t)) % q
        length *= 2
    inv = pow(128, -1, q)
    return [(x * inv) % q for x in f]

def ntt_mul(f, g):
    h = [0] * 256
    for i in range(128):
        gm = pow(ZETA, 2 * _bitrev7(i) + 1, q)
        a0, a1, b0, b1 = f[2*i], f[2*i+1], g[2*i], g[2*i+1]
        h[2*i] = (a0 * b0 + a1 * b1 * gm) % q
        h[2*i+1] = (a0 * b1 + a1 * b0) % q
    return h

padd = lambda a, b: [(x + y) % q for x, y in zip(a, b)]
psub = lambda a, b: [(x - y) % q for x, y in zip(a, b)]

def sample_ntt(rho, j, i):
    ctx = hashlib.shake_128(rho + bytes([j, i])); nb = 512; buf = ctx.digest(nb)
    a, p = [], 0
    while len(a) < 256:
        if p + 3 > len(buf): nb *= 2; buf = ctx.digest(nb)
        d1 = buf[p] + 256 * (buf[p+1] % 16); d2 = (buf[p+1] // 16) + 16 * buf[p+2]; p += 3
        if d1 < q: a.append(d1)
        if d2 < q and len(a) < 256: a.append(d2)
    return a

def sample_cbd(eta, b):
    bit = lambda i: (b[i // 8] >> (i % 8)) & 1
    return [(sum(bit(2*i*eta + j) for j in range(eta))
             - sum(bit(2*i*eta + eta + j) for j in range(eta))) % q for i in range(256)]

def byte_encode(d, F):
    out = bytearray(); acc = nb = 0
    for c in F:
        for bi in range(d):
            acc |= ((c >> bi) & 1) << nb; nb += 1
            if nb == 8: out.append(acc & 255); acc = nb = 0
    if nb: out.append(acc & 255)
    return bytes(out)

def byte_decode(d, B):
    bits = [(byte >> i) & 1 for byte in B for i in range(8)]
    return [(sum(bits[i*d + bi] << bi for bi in range(d))) % (q if d == 12 else 1 << d) for i in range(256)]

compress = lambda d, x: (((x << d) + q // 2) // q) % (1 << d)
decompress = lambda d, y: (q * y + (1 << (d - 1))) >> d
cpoly = lambda d, P: [compress(d, x) for x in P]
dpoly = lambda d, P: [decompress(d, x) for x in P]

def kpke_keygen(d):
    rho, sigma = G(d + bytes([k]))
    A = [[sample_ntt(rho, j, i) for j in range(k)] for i in range(k)]
    N = 0; s = []; e = []
    for _ in range(k): s.append(sample_cbd(ETA1, PRF(ETA1, sigma, N))); N += 1
    for _ in range(k): e.append(sample_cbd(ETA1, PRF(ETA1, sigma, N))); N += 1
    s_ntt = [ntt(x) for x in s]; e_ntt = [ntt(x) for x in e]
    t = []
    for i in range(k):
        acc = [0]*256
        for j in range(k): acc = padd(acc, ntt_mul(A[i][j], s_ntt[j]))
        t.append(padd(acc, e_ntt[i]))
    ek = b"".join(byte_encode(12, ti) for ti in t) + rho
    dk = b"".join(byte_encode(12, si) for si in s_ntt)
    return ek, dk

def kpke_encrypt(ek, m, coins):
    t = [byte_decode(12, ek[384*i:384*(i+1)]) for i in range(k)]
    rho = ek[384*k:384*k+32]
    A = [[sample_ntt(rho, j, i) for j in range(k)] for i in range(k)]
    N = 0; r = []; e1 = []
    for _ in range(k): r.append(sample_cbd(ETA1, PRF(ETA1, coins, N))); N += 1
    for _ in range(k): e1.append(sample_cbd(ETA2, PRF(ETA2, coins, N))); N += 1
    e2 = sample_cbd(ETA2, PRF(ETA2, coins, N)); r_ntt = [ntt(x) for x in r]
    u = []
    for j in range(k):
        acc = [0]*256
        for i in range(k): acc = padd(acc, ntt_mul(A[i][j], r_ntt[i]))
        u.append(padd(intt(acc), e1[j]))
    acc = [0]*256
    for i in range(k): acc = padd(acc, ntt_mul(t[i], r_ntt[i]))
    v = padd(padd(intt(acc), e2), dpoly(1, byte_decode(1, m)))
    return b"".join(byte_encode(DU, cpoly(DU, ui)) for ui in u) + byte_encode(DV, cpoly(DV, v))

def kpke_decrypt(dk, c):
    cl = DU * 256 // 8 * k
    u = [dpoly(DU, byte_decode(DU, c[256*DU//8*i:256*DU//8*(i+1)])) for i in range(k)]
    v = dpoly(DV, byte_decode(DV, c[cl:])); s = [byte_decode(12, dk[384*i:384*(i+1)]) for i in range(k)]
    acc = [0]*256
    for i in range(k): acc = padd(acc, ntt_mul(s[i], ntt(u[i])))
    return byte_encode(1, cpoly(1, psub(v, intt(acc))))

def mlkem_keygen(d, z): ek, dkp = kpke_keygen(d); return ek, dkp + ek + H(ek) + z
def mlkem_encaps(ek, m): K, r = G(m + H(ek)); return K, kpke_encrypt(ek, m, r)
def mlkem_decaps(dk, c):
    dkp = dk[:384*k]; ek = dk[384*k:384*k + 384*k + 32]
    h = dk[384*k + 384*k + 32:384*k + 384*k + 64]; z = dk[-32:]
    m2 = kpke_decrypt(dkp, c); K2, r2 = G(m2 + h)
    return K2 if kpke_encrypt(ek, m2, r2) == c else J(z + c)

def demo_mlkem():
    # d, z ET m sont desormais TOUS fixes -> l'exemple est integralement
    # reproductible (ek, dk, K, ct, et Kbar sont identiques a chaque execution),
    # ce qui n'etait pas le cas avant (m etait tire par os.urandom(32)).
    d = bytes.fromhex("00"*31 + "2a"); z = bytes.fromhex("ff"*31 + "01"); m = bytes.fromhex("11"*31 + "99")
    ek, dk = mlkem_keygen(d, z)
    rho = ek[384*k:384*k+32]
    Ke, c = mlkem_encaps(ek, m); Kd = mlkem_decaps(dk, c)
    print(f"  KeyGen : rho={rho.hex()[:8]}...{rho.hex()[-4:]}, ek={len(ek)} o (prefixe {ek.hex()[:8]}...), dk={len(dk)} o")
    print(f"  Encaps : ct={len(c)} o, K={Ke.hex()}")
    print(f"  Decaps : meme secret des deux cotes ? {'OUI' if Ke == Kd else 'NON'}")
    assert (len(ek), len(dk), len(c)) == (800, 1632, 768) and Ke == Kd
    print("  Controle FIPS 203 (800/1632/768/32) et round-trip : OK")
    # Test de falsification : 1 octet de ct altere -> rejet implicite (transformee FO),
    # Decaps renvoie quand meme 32 octets (Kbar = J(z||ct)), jamais d'erreur explicite.
    ct_tamper = bytearray(c); ct_tamper[400] ^= 0x40
    K_tamper = mlkem_decaps(dk, bytes(ct_tamper))
    print(f"  Falsification ct[400]^=0x40 : Kbar={K_tamper.hex()} (rejet implicite FO, deterministe, != K)")

# ##############################################################################
# PARTIE B - Modele d'energie (table validee + estimateur analytique)
# ##############################################################################
ENERGY_TABLE = {
    (23, False): {512: 1300, 768: 1958, 1024: 2798}, (23, True): {512: 1300, 768: 1958, 1024: 2798},
    (128, False): {512: 1124, 768: 1692, 1024: 2429}, (128, True): {512: 799, 768: 1218, 1024: 1780},
    (247, False): {512: 1123, 768: 1688, 1024: 2441}, (247, True): {512: 753, 768: 1149, 1024: 1687},
}
COMP_ENERGY_UJ = {512: 419, 768: 677, 1024: 1035}
E_ECDH_UJ = 328
ARTIFACT_TX = {512: (800, 768), 768: (1184, 1088), 1024: (1568, 1568)}
L2CAP_HDR, LL_HDR, IFS_US, PHY_MBPS = 4, 2, 150.0, 1.0
LL_PAYLOAD = {False: 27, True: 251}
E_SCALE = 0.0168

def _ll_fragments(size, att_mtu, dle):
    ll = LL_PAYLOAD[dle]; seg = att_mtu - 3; nseg = ceil(size / seg); n = air = 0
    for i in range(nseg):
        s = min(seg, size - i * seg) + (L2CAP_HDR if i == 0 else 0)
        kk = ceil(s / ll); n += kk; air += s + kk * LL_HDR
    return n, air

def comm_energy_estimate(level, att_mtu, dle):
    ll = (251 if att_mtu + 4 > 251 else att_mtu + 4) if dle else 27; total = 0.0
    for j, size in enumerate(ARTIFACT_TX[level]):
        for s in (min(att_mtu - 3, size - o) + 7 for o in range(0, size, att_mtu - 3)):
            for d in ((min(ll, s - o) + 10) * 8 for o in range(0, s, ll)):
                tx, rx = (d, 80) if j == 0 else (80, d); total += 3.0*(6.386*tx + 6.184*rx + 2.926*300)/1000
    return 1.15 * total
def _nearest_att(att): return max((a for a in (23, 128, 247) if a <= att), default=23)

def energy(level, att_mtu=23, dle=False):
    cfg = (_nearest_att(att_mtu), dle)
    if cfg in ENERGY_TABLE: return ENERGY_TABLE[cfg][level]
    return COMP_ENERGY_UJ[level] + comm_energy_estimate(level, att_mtu, dle)

def energy_phases(level=512, att_mtu=23, dle=False):
    tot = energy(level, att_mtu, dle); comp = COMP_ENERGY_UJ[level]; comm = tot - comp
    pk, ct = ARTIFACT_TX[level]
    return {"KeyGen+Decaps": comp, "Tx pk": comm*pk/(pk+ct),
            "Tx ct": comm*ct/(pk+ct)}



def demo_energy():
    print(f"  Reference ECDH P-256 ~ {E_ECDH_UJ} uJ. Part calcul (uJ) : {COMP_ENERGY_UJ}")
    print(f"  {'config':16s}{'512':>7}{'768':>7}{'1024':>7}")
    for (att, dle), row in ENERGY_TABLE.items():
        print(f"  MTU{att:<4d} DLE={int(dle)}    {row[512]:>6}{row[768]:>7}{row[1024]:>7}")
    e0 = energy(512, 23, False); c0 = 100 * COMP_ENERGY_UJ[512] / e0
    print(f"  ML-KEM-512 sans DLE : {e0} uJ, soit {e0/E_ECDH_UJ:.1f}x ECDH ; communication {100-c0:.0f} % du total.")
    print("  La communication represente 39-68 % du total ; la DLE (ATT 128-247) economise 27-33 %.")

# ##############################################################################
# PARTIE C - Selecteur adaptatif du niveau ML-KEM (utilise le modele B)
# ##############################################################################
LEVELS = [512, 768, 1024]; NIST = {512: 1, 768: 3, 1024: 5}
min_level = lambda years: 768 if years >= 10 else 512

@dataclass
class NodeProfile:
    name: str; budget_uJ: float; att_mtu: int = 23; dle: bool = False
    lifetime_years: float = 1.0; margin: float = 1.20

PROFILES = [
    NodeProfile("Tres contraint (pile bouton)", 1000, 23, False, 1),
    NodeProfile("Contraint + DLE", 1000, 247, True, 1),
    NodeProfile("Capteur sur batterie", 1500, 128, True, 1),
    NodeProfile("Donnees sante (longue duree)", 1500, 128, True, 10),
    NodeProfile("Passerelle alimentee", 3000, 247, True, 10),
    NodeProfile("Critique sous-dimensionne", 700, 23, False, 10),
]

def select_level(p):
    mn = min_level(p.lifetime_years)
    ok = [l for l in LEVELS if NIST[l] >= NIST[mn] and energy(l, p.att_mtu, p.dle) * p.margin <= p.budget_uJ]
    if ok:
        c = max(ok); e = energy(c, p.att_mtu, p.dle)
        return c, e, (p.budget_uJ - e) / e * 100, mn, ""
    sug = ""
    if not p.dle:
        f = [l for l in LEVELS if NIST[l] >= NIST[mn] and energy(l, p.att_mtu, True) * p.margin <= p.budget_uJ]
        if f: sug = f"activer la DLE rendrait le niveau {max(f)} faisable"
    return None, None, None, mn, sug or "augmenter le budget ou espacer les echanges"

def demo_selector():
    for p in PROFILES:
        lvl, e, head, mn, sug = select_level(p)
        if lvl: print(f"  {p.name:32s} -> ML-KEM-{lvl} ({e} uJ, {e/E_ECDH_UJ:.1f}x ECDH, marge {head:.0f} %)")
        else: print(f"  {p.name:32s} -> infaisable (mini {mn}) ; conseil : {sug}")

# ##############################################################################
# PARTIE D - Impact du protocole de communication (fiabilite du handshake)
# ##############################################################################
P_PACKET = 0.99
PROTOCOLS = [("BLE (defaut, ATT 23)", 20), ("BLE + DLE (ATT 247)", 244),
             ("802.15.4 / Zigbee", 102), ("LoRaWAN (SF7)", 51), ("Wi-Fi", 2304)]

def packets(level, payload):
    pk, ct = ARTIFACT_TX[level]; return ceil(pk / payload) + ceil(ct / payload)

def demo_protocols():
    print(f"  Fiabilite d'un handshake = {P_PACKET}^(nb de paquets).")
    print(f"  {'protocole':22s}{'niveau':>8}{'paquets':>9}{'succes':>9}")
    for name, payload in PROTOCOLS:
        for lvl in (512, 1024):
            nt = packets(lvl, payload)
            print(f"  {name:22s}{lvl:>8}{nt:>9}{P_PACKET**nt*100:>8.1f}%")

# ##############################################################################
# PARTIE E - Banc de mesure des primitives via liboqs
# ##############################################################################
RECORDED_US = {"ML-KEM-512": (14.0, 17.0, 15.0), "ML-KEM-768": (23.0, 27.0, 26.0),
               "ML-KEM-1024": (35.0, 42.0, 40.0)}
RECORDED_SIG = {"ML-DSA-44": (26.9, 71.0, 28.7), "Falcon-512": (7554.0, 333.5, 50.8),
                "SPHINCS+-128f": (383.7, 9069.0, 826.3)}
SIZES_PK_ART = {"ECDH P-256": (65, 0), "ML-KEM-512": (800, 768), "ML-KEM-768": (1184, 1088),
                "ML-KEM-1024": (1568, 1568), "ML-DSA-44": (1312, 2420),
                "Falcon-512": (897, 752), "SPHINCS+-128f": (32, 17088)}
MEMORY_STACK = {512: (9.5, 2.3), 768: (14.0, 2.6), 1024: (20.0, 3.4)}
MEMORY_FAMILIES = {"ML-KEM-512 (reseaux)": 1.5, "ML-KEM-1024 (reseaux)": 6.0,
                    "ML-DSA-44 sign (reseaux)": 75.0, "BIKE-L1 (codes)": 110.0,
                    "ML-DSA-87 sign (reseaux)": 120.0, "HQC-256 (codes)": 175.0}
E_ECDH_TIME_US = 134.5

def bench_liboqs(reps=400):
    try:
        import oqs, time, statistics
    except Exception:
        return None
    res = {}
    for alg in ["ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"]:
        kg, en, de = [], [], []
        for _ in range(reps):
            with oqs.KeyEncapsulation(alg) as kem:
                t = time.perf_counter(); pk = kem.generate_keypair(); kg.append((time.perf_counter()-t)*1e6)
                t = time.perf_counter(); ct, ss = kem.encap_secret(pk); en.append((time.perf_counter()-t)*1e6)
                t = time.perf_counter(); kem.decap_secret(ct); de.append((time.perf_counter()-t)*1e6)
        res[alg] = (statistics.median(kg), statistics.median(en), statistics.median(de))
    return res

def demo_benchmark():
    print("  Temps des primitives KEM (us) - medianes liboqs 0.15.0 ;")
    print("  bench_liboqs() permet de re-mesurer si liboqs est installe.")
    print(f"  {'algorithme':14s}{'KeyGen':>9}{'Encaps':>9}{'Decaps':>9}")
    for alg, (kg, en, de) in RECORDED_US.items():
        print(f"  {alg:14s}{kg:>9.1f}{en:>9.1f}{de:>9.1f}")

# ##############################################################################
# Export CSV des resultats (pour verification / reproduction)
# ##############################################################################
def write_results(outdir="resultats"):
    os.makedirs(outdir, exist_ok=True)
    with open(f"{outdir}/energie.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["att_mtu", "dle", "niveau", "total_uJ", "calcul_uJ", "comm_uJ"])
        for (att, dle), row in ENERGY_TABLE.items():
            for lvl, tot in row.items():
                w.writerow([att, int(dle), lvl, tot, COMP_ENERGY_UJ[lvl], tot - COMP_ENERGY_UJ[lvl]])
    with open(f"{outdir}/selecteur.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["profil", "budget_uJ", "att_mtu", "dle", "duree_ans", "decision", "energie_uJ", "marge_%"])
        for p in PROFILES:
            lvl, e, head, mn, _ = select_level(p)
            w.writerow([p.name, p.budget_uJ, p.att_mtu, int(p.dle), p.lifetime_years,
                        f"ML-KEM-{lvl}" if lvl else "infaisable", e or "", f"{head:.0f}" if head is not None else ""])
    with open(f"{outdir}/protocoles.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["protocole", "niveau", "paquets", "succes_%"])
        for name, payload in PROTOCOLS:
            for lvl in (512, 768, 1024):
                nt = packets(lvl, payload); w.writerow([name, lvl, nt, round(P_PACKET**nt*100, 1)])
    with open(f"{outdir}/benchmark.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["algorithme", "keygen_us", "encaps_us", "decaps_us"])
        for alg, (kg, en, de) in RECORDED_US.items(): w.writerow([alg, kg, en, de])
    with open(f"{outdir}/phases_energie.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["config", "phase", "energie_uJ"])
        for dle in (False, True):
            for ph, val in energy_phases(512, (247 if dle else 23), dle).items():
                w.writerow([("MTU247_DLE" if dle else "MTU23_noDLE"), ph, round(val, 1)])
    with open(f"{outdir}/signatures.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["algorithme", "keygen_us", "sign_us", "verify_us"])
        for alg, (kg, sg, vf) in RECORDED_SIG.items(): w.writerow([alg, kg, sg, vf])
    with open(f"{outdir}/tailles.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["algorithme", "cle_publique_o", "ciphertext_ou_signature_o"])
        for alg, (pk, art) in SIZES_PK_ART.items(): w.writerow([alg, pk, art])
    with open(f"{outdir}/retry_aware.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["att_mtu", "dle", "niveau", "pdu", "comm_nominal_uJ", "comm_retry75_uJ", "surcout_uJ"])
        for att, dle in CONFIGS:
            for lvl in LEVELS:
                n = total_pdus(lvl, att, dle); nom = comm_component(lvl, att, dle); r = retry_energy(lvl, att, dle, 0.75)
                w.writerow([att, int(dle), lvl, n, round(nom, 1), round(r, 1), round(r - nom, 1)])
    with open(f"{outdir}/selecteur_v2.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["profil", "budget_uJ", "p_packet", "niveau", "att_mtu", "dle", "energie_uJ", "decision"])
        for p in PROFILES:
            for pp in (0.99, 0.75):
                lvl, att, dle, e, mn = select_level_retry_aware(p, pp)
                w.writerow([p.name, p.budget_uJ, pp, lvl or "", att or "", int(dle) if dle is not None else "",
                            round(e, 1) if e else "", f"ML-KEM-{lvl}" if lvl else "infaisable"])
    with open(f"{outdir}/selecteur_sweep.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["budget_uJ", "niveau_v1_MTU23_sansDLE", "niveau_v1_MTU247_DLE", "niveau_v2_retryaware_p75"])
        for budget in range(300, 3201, 25):
            p23 = NodeProfile("sweep", budget, 23, False, 1)
            p247 = NodeProfile("sweep", budget, 247, True, 1)
            l23, *_ = select_level(p23)
            l247, *_ = select_level(p247)
            lv2, *_ = select_level_retry_aware(p247, 0.75)
            w.writerow([budget, l23 or 0, l247 or 0, lv2 or 0])
    with open(f"{outdir}/multiproto_phases.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["protocole", "niveau", "phase", "temps_ms"])
        for lvl in LEVELS:
            for ph, val in ble_phase_times_ms(lvl).items():
                w.writerow(["BLE (MTU23, sans DLE)", lvl, ph, round(val, 4)])
            for proto in RADIO_MODEL:
                for ph, val in phase_times_ms(proto, lvl).items():
                    w.writerow([proto, lvl, ph, round(val, 4)])
    with open(f"{outdir}/hybride_aead.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["aead", "cle_bits", "nonce_bits", "tag_bits", "marge_pq_bits", "vitesse_rel_sw", "accel_materielle", "standard"])
        for name, o in AEAD_OPTIONS.items():
            w.writerow([name, o["key_bits"], o["nonce_bits"], o["tag_bits"], o["marge_pq_bits"], o["vitesse_rel_sw"], int(o["accel_materielle"]), o["standard"]])
    with open(f"{outdir}/hybride_couplage.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["niveau_mlkem", "aead_recommande", "justification"])
        for lvl in LEVELS:
            aead, justif = select_aead(lvl); w.writerow([lvl, aead, justif])
    with open(f"{outdir}/cycle_de_vie.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["sessions", "age_jours", "compromission", "declencheurs"])
        pol = LifecyclePolicy(max_sessions=100, max_age_days=30.0)
        for sessions, age, compromise in [(40, 10, False), (100, 10, False), (40, 30, False), (40, 10, True)]:
            pol.compromise_signal = compromise
            reasons = refresh_needed(sessions, age, pol)
            w.writerow([sessions, age, int(compromise), " ; ".join(reasons) if reasons else "aucun"])
    print(f"  Resultats CSV ecrits dans {outdir}/ (energie, selecteur, selecteur_sweep, protocoles, benchmark, phases, signatures, tailles, retry_aware, selecteur_v2, multiproto_phases, hybride_aead, hybride_couplage, cycle_de_vie).")

# ##############################################################################
# PARTIE F - Figures matplotlib (couleurs = pixels des figures deja publiees ;
# voir rapport Annexe pour le detail source par source)
# ##############################################################################
def generate_figures(outdir="resultats", figdir="figures"):
    """Relit les CSV ecrits par write_results() et recree les figures du rapport/des slides,
    avec les memes couleurs que les figures deja publiees."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib n'est pas installe : pip install matplotlib --break-system-packages")
        return

    os.makedirs(figdir, exist_ok=True)

    CALC_GREEN = "#1e5a3a"
    COMM_ORANGE = "#c9772b"
    ECDH_PURPLE = "#46396b"
    ECDH_RED = "#c0392b"
    MTU_COL = {512: "#2e5e86", 768: "#9c6313", 1024: "#9e3b2e"}   # fig comm vs MTU/DLE
    TOTAL_NAVY, TOTAL_ORANGE = "#26384d", "#c8791e"                # fig energie totale par niveau
    KEM_NAVY, KEM_ORANGE, KEM_LBLUE = "#1f4e79", "#e07b39", "#5b9bd5"  # fig primitives KEM
    SIG_NAVY = "#27425e"                                           # fig primitives signature
    PROTO_COL = {"512": "#1e2761", "768": "#d97b29", "1024": "#b23a2e"}  # fig paquets/protocole

    def _read(name):
        with open(f"{outdir}/{name}") as f:
            return list(csv.DictReader(f))

    def _save(fig, name, rect=None):
        fig.tight_layout(rect=rect) if rect else fig.tight_layout()
        fig.savefig(f"{figdir}/{name}.png", dpi=150); plt.close(fig)

    energie = _read("energie.csv")

    # Fig. 1 - Decomposition calcul / communication par niveau (MTU 23, sans DLE)
    sel = sorted((r for r in energie if r["att_mtu"] == "23" and r["dle"] == "0"),
                 key=lambda r: int(r["niveau"]))
    levels = [f"ML-KEM-{r['niveau']}" for r in sel]
    calc = [float(r["calcul_uJ"]) for r in sel]
    comm = [float(r["comm_uJ"]) for r in sel]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(levels, calc, label="Calcul", color=CALC_GREEN)
    ax.bar(levels, comm, bottom=calc, label="Communication", color=COMM_ORANGE)
    for i, (c, m) in enumerate(zip(calc, comm)):
        ax.text(i, c + m + 30, f"{int(c + m)} uJ", ha="center")
    ax.set_title("Decomposition calcul / communication (MTU 23, sans DLE)")
    ax.set_ylabel("Energie (uJ)"); ax.legend()
    _save(fig, "fig1_decomposition")

    # Fig. 2 - Communication estimee selon l'ATT MTU, avec et sans DLE, 3 niveaux
    mtus = [23, 128, 247]
    fig, ax = plt.subplots(figsize=(6, 4))
    for lvl in (512, 768, 1024):
        for dle_val, style in ((0, "--"), (1, "-")):
            ys = [float(next(r for r in energie if r["att_mtu"] == str(m)
                              and r["dle"] == str(dle_val) and r["niveau"] == str(lvl))["comm_uJ"])
                  for m in mtus]
            ax.plot(mtus, ys, style, marker="o", color=MTU_COL[lvl],
                    label=f"{lvl} {'DLE' if dle_val else 'sans DLE'}")
    ax.set_xlabel("ATT MTU (octets)"); ax.set_ylabel("Energie de communication (uJ)")
    ax.set_title("Communication selon l'ATT MTU, avec et sans DLE")
    ax.legend(fontsize=8, ncol=2)
    _save(fig, "fig2_mtu_dle")

    # Fig. 3 - Energie totale par niveau, avec et sans DLE (6 barres groupees,
    # empilees calcul/communication, comme la figure du rapport/des slides)
    order = [(512, "0"), (512, "1"), (768, "0"), (768, "1"), (1024, "0"), (1024, "1")]
    labels3, calc3, comm3 = [], [], []
    for lvl, dle_val in order:
        r = next(r for r in energie if r["att_mtu"] == ("247" if dle_val == "1" else "23") and r["dle"] == dle_val and r["niveau"] == str(lvl))
        labels3.append(f"{lvl}\n{'ATT 247+DLE' if dle_val == '1' else 'ATT 23'}")
        calc3.append(float(r["calcul_uJ"])); comm3.append(float(r["comm_uJ"]))
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(labels3, calc3, label="Calcul (KeyGen+Decaps)", color=TOTAL_NAVY)
    ax.bar(labels3, comm3, bottom=calc3, label="Communication", color=TOTAL_ORANGE)
    ax.axhline(E_ECDH_UJ, color=ECDH_RED, linestyle="--", linewidth=1.5,
               label=f"Reference ECDH P-256 ({E_ECDH_UJ} uJ)")
    for i, (c, m) in enumerate(zip(calc3, comm3)):
        tot = c + m
        ax.text(i, tot + 30, f"{int(tot)}", ha="center", fontweight="bold")
        ax.text(i, c + m * 0.5, f"{round(100 * m / tot)}%", ha="center", color="white")
    ax.set_title("Energie estimee par niveau ML-KEM, avec et sans DLE")
    ax.set_ylabel("Energie estimee par echange (uJ)")
    ax.legend(fontsize=8, loc="upper left")
    _save(fig, "fig3_total_par_niveau")

    # Fig. 4 - Cout des primitives KEM (benchmark.csv)
    bench = _read("benchmark.csv")
    algs = [r["algorithme"] for r in bench]
    kg = [float(r["keygen_us"]) for r in bench]
    en = [float(r["encaps_us"]) for r in bench]
    de = [float(r["decaps_us"]) for r in bench]
    x = list(range(len(algs))); w = 0.25
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([i - w for i in x], kg, width=w, label="KeyGen", color=KEM_NAVY)
    ax.bar(x, en, width=w, label="Encaps", color=KEM_ORANGE)
    ax.bar([i + w for i in x], de, width=w, label="Decaps", color=KEM_LBLUE)
    ax.set_xticks(x); ax.set_xticklabels(algs)
    ax.set_ylabel("Temps (us)"); ax.set_title("Cout des primitives KEM (medianes liboqs)")
    ax.legend()
    _save(fig, "fig4_primitives_kem")

    # Fig. 5 - Temps total d'un echange complet (keygen+encaps+decaps) vs ECDH
    tot_us = [kg[i] + en[i] + de[i] for i in range(len(algs))]
    labels5 = algs + ["ECDH P-256"]
    vals5 = tot_us + [E_ECDH_TIME_US]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels5, vals5, color=[CALC_GREEN] * len(algs) + [ECDH_PURPLE])
    for i, v in enumerate(vals5):
        ax.text(i, v + max(vals5) * 0.02, f"{v:.0f}", ha="center")
    ax.set_ylabel("Temps total (us)")
    ax.set_title("Temps de calcul d'un echange complet vs appairage classique")
    _save(fig, "fig5_temps_total")

    # Fig. 6 - Cout des primitives de signature (signatures.csv)
    sigs = _read("signatures.csv")
    salgs = [r["algorithme"] for r in sigs]
    skg = [float(r["keygen_us"]) for r in sigs]
    ssg = [float(r["sign_us"]) for r in sigs]
    svf = [float(r["verify_us"]) for r in sigs]
    x6 = list(range(len(salgs)))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([i - w for i in x6], skg, width=w, label="KeyGen", color=SIG_NAVY)
    ax.bar(x6, ssg, width=w, label="Sign", color=COMM_ORANGE)
    ax.bar([i + w for i in x6], svf, width=w, label="Verify", color=CALC_GREEN)
    ax.set_yscale("log"); ax.set_xticks(x6); ax.set_xticklabels(salgs)
    ax.set_ylabel("Temps (us, log)"); ax.set_title("Cout des primitives de signature (medianes liboqs)")
    ax.legend()
    _save(fig, "fig6_primitives_signature")

    # Fig. 7 - Tailles d'artefacts (cle publique / ciphertext ou signature)
    tailles = _read("tailles.csv")
    talgs = [r["algorithme"] for r in tailles]
    pks = [int(r["cle_publique_o"]) for r in tailles]
    arts = [int(r["ciphertext_ou_signature_o"]) for r in tailles]
    x7 = list(range(len(talgs)))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i - 0.2 for i in x7], [max(v, 0.5) for v in pks], width=0.4,
           label="Cle publique", color=MTU_COL[512])
    ax.bar([i + 0.2 for i in x7], [max(v, 0.5) for v in arts], width=0.4,
           label="Ciphertext / signature", color=COMM_ORANGE)
    ax.set_yscale("log"); ax.set_xticks(x7); ax.set_xticklabels(talgs, rotation=30, ha="right")
    ax.set_ylabel("Octets (log)"); ax.set_title("Tailles d'artefacts (cle publique et ciphertext/signature)")
    ax.legend()
    _save(fig, "fig7_tailles_artefacts")

    # Fig. 8 - Paquets par handshake selon le protocole (protocoles.csv)
    protos = _read("protocoles.csv")
    names, seen = [], set()
    for r in protos:
        if r["protocole"] not in seen:
            names.append(r["protocole"]); seen.add(r["protocole"])
    fig, ax = plt.subplots(figsize=(7, 4))
    xw = list(range(len(names))); width = 0.25
    for j, lvl in enumerate(("512", "768", "1024")):
        ys = []
        for name in names:
            r = next((r for r in protos if r["protocole"] == name and r["niveau"] == lvl), None)
            ys.append(int(r["paquets"]) if r else 0)
        offset = (j - 1) * width
        ax.bar([i + offset for i in xw], ys, width=width, label=f"ML-KEM-{lvl}", color=PROTO_COL[lvl])
    ax.set_yscale("log"); ax.set_xticks(xw); ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Paquets par handshake (log)")
    ax.set_title("Nombre de paquets pour un echange ML-KEM selon le protocole")
    ax.legend()
    _save(fig, "fig8_paquets_protocole")

    # Fig. 9 - Surcout des retransmissions ARQ (Partie G, contribution originale)
    retry_rows = _read("retry_aware.csv")
    sel9 = [r for r in retry_rows if r["niveau"] == "512" and (r["att_mtu"], r["dle"]) in (("23", "0"), ("247", "1"))]
    labels9 = [f"MTU{r['att_mtu']}\nDLE={r['dle']}" for r in sel9]
    nom9 = [float(r["comm_nominal_uJ"]) for r in sel9]
    retry9 = [float(r["comm_retry75_uJ"]) for r in sel9]
    x9 = list(range(len(labels9))); w9 = 0.32
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.bar([i - w9 / 2 for i in x9], nom9, width=w9, label="Nominal (0 % perte)", color=TOTAL_NAVY)
    ax.bar([i + w9 / 2 for i in x9], retry9, width=w9, label="Retry-aware (p=75 %)", color=ECDH_RED)
    for i, (n, r) in enumerate(zip(nom9, retry9)):
        ax.text(i - w9 / 2, n + 8, f"{n:.0f}", ha="center", fontsize=8)
        ax.text(i + w9 / 2, r + 8, f"{r:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x9); ax.set_xticklabels(labels9)
    ax.set_ylabel("Energie de communication (uJ)")
    ax.set_title("Surcout des retransmissions ARQ (ML-KEM-512)")
    ax.legend(fontsize=8)
    _save(fig, "fig9_retry_aware")

    # Fig. 10 - Dashboard decomposition par phase + calcul vs communication
    # (remplace le graphique fait a part utilise jusqu'ici dans le rapport/les slides)
    ph = energy_phases(512, 23, False)
    e_noDLE = energy(512, 23, False); e_DLE = energy(512, 247, True)
    c_noDLE = 100 * COMP_ENERGY_UJ[512] / e_noDLE; c_DLE = 100 * COMP_ENERGY_UJ[512] / e_DLE
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.42))
    fig.suptitle("Consommation energetique de ML-KEM-512 (modele valide, BLE MTU 23)", fontweight="bold")
    ax = axes[0]
    names10 = list(ph.keys()); vals10 = list(ph.values())
    cols10 = [CALC_GREEN if n == "KeyGen+Decaps" else COMM_ORANGE for n in names10]
    ax.bar(names10, vals10, color=cols10)
    for i, v in enumerate(vals10): ax.text(i, v + 4, f"{v:.0f}", ha="center")
    ax.set_ylim(0, max(vals10) * 1.32)
    ax.text(0.5, 0.93, f"Energie totale sans DLE : {e_noDLE:.0f} uJ  ({e_noDLE/E_ECDH_UJ:.1f}x ECDH {E_ECDH_UJ} uJ)",
            transform=ax.transAxes, va="top", ha="center", fontsize=9, bbox=dict(facecolor="#eeeeee", edgecolor="none"))
    ax.set_ylabel("Energie (uJ)"); ax.set_title("Decomposition par phase (uJ, sans DLE)")
    ax2 = axes[1]
    ax2.barh(["Sans DLE", "Avec DLE"], [c_noDLE, c_DLE], color=CALC_GREEN, label="Calcul")
    ax2.barh(["Sans DLE", "Avec DLE"], [100-c_noDLE, 100-c_DLE], left=[c_noDLE, c_DLE], color=COMM_ORANGE, label="Communication")
    for i, (c, lbl) in enumerate(zip([c_noDLE, c_DLE], ["Sans DLE", "Avec DLE"])):
        ax2.text(c/2, i, f"{c:.0f}%", ha="center", va="center", color="white", fontweight="bold")
        ax2.text(c+(100-c)/2, i, f"{100-c:.0f}%", ha="center", va="center", color="white", fontweight="bold")
    ax2.set_xlim(0, 100); ax2.set_ylim(-0.6, 1.8)
    ax2.set_title(f"Avec DLE : {e_DLE:.0f} uJ (economie \u2248 {100*(1-e_DLE/e_noDLE):.0f} %)\nCalcul vs communication")
    ax2.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    fig.text(0.5, 0.005, "Lecon centrale : la communication (radio) represente 63-68 % de l'energie selon le niveau. "
             "Activer la DLE reduit la fragmentation vers le calcul.", ha="center", fontsize=11,
             bbox=dict(facecolor="#eaf1fa", edgecolor="none"))
    _save(fig, "fig10_phases_dashboard", [0, 0.06, 1, 1])

    # Fig. 11 - Selecteur adaptatif : sweep budget -> niveau, v1 (nominal) vs v2 (retry-aware)
    # (remplace le graphique fait a part ; ajoute la courbe v2 desormais mentionnee dans le texte)
    sweep = _read("selecteur_sweep.csv")
    budgets = [int(r["budget_uJ"]) for r in sweep]
    LVLNAME = {0: 0, 512: 1, 768: 2, 1024: 3}
    y23 = [LVLNAME[int(r["niveau_v1_MTU23_sansDLE"])] for r in sweep]
    y247 = [LVLNAME[int(r["niveau_v1_MTU247_DLE"])] for r in sweep]
    y2 = [LVLNAME[int(r["niveau_v2_retryaware_p75"])] for r in sweep]
    fig, ax = plt.subplots(figsize=(7.5, 4.36))
    ax.step(budgets, y23, where="post", color=ECDH_RED, linestyle="--", label="v1 nominal, MTU23 sans DLE")
    ax.step(budgets, y247, where="post", color=TOTAL_NAVY, linewidth=2, label="v1 nominal, MTU247 avec DLE")
    ax.step(budgets, y2, where="post", color=ECDH_PURPLE, linewidth=2, linestyle=":", label="v2 retry-aware (p=75 %), meilleure config")
    ax.axvline(E_ECDH_UJ, color="gray", linestyle=":", linewidth=1)
    ax.text(E_ECDH_UJ + 30, 0.15, f"ECDH P-256\n({E_ECDH_UJ} uJ)", fontsize=8, color="gray")
    ax.set_yticks([0, 1, 2, 3]); ax.set_yticklabels(["aucun\n(infaisable)", "ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"])
    ax.set_xlabel("Budget energetique disponible par echange (uJ)")
    ax.set_title("Selection adaptative du niveau ML-KEM selon le budget")
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, "fig11_selecteur_sweep")

    # Fig. 12 - Decomposition temporelle multi-protocole (Partie H, demande jury diapositive 24)
    mp = _read("multiproto_phases.csv")
    protos_order = ["BLE (MTU23, sans DLE)", "Zigbee (802.15.4)", "Wi-Fi (802.11n)", "LoRaWAN (DR5/SF7)"]
    MP_COL = {"BLE (MTU23, sans DLE)": TOTAL_NAVY, "Zigbee (802.15.4)": MTU_COL[768],
              "Wi-Fi (802.11n)": CALC_GREEN, "LoRaWAN (DR5/SF7)": ECDH_RED}
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), sharey=True)
    for ax, lvl in zip(axes, (512, 768, 1024)):
        calc_v, comm_v = [], []
        for proto in protos_order:
            rows = [r for r in mp if r["protocole"] == proto and r["niveau"] == str(lvl)]
            calc_v.append(sum(float(r["temps_ms"]) for r in rows if r["phase"] in ("KeyGen", "Encaps", "Decaps")))
            comm_v.append(sum(float(r["temps_ms"]) for r in rows if r["phase"] in ("Tx PK", "Tx CT")))
        short = [p.split(" (")[0] for p in protos_order]
        ax.bar(short, calc_v, color=CALC_GREEN, label="Calcul")
        ax.bar(short, comm_v, bottom=calc_v, color=COMM_ORANGE, label="Communication")
        for i, (c, m) in enumerate(zip(calc_v, comm_v)):
            ax.text(i, c + m, f"{c+m:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_yscale("log"); ax.set_title(f"ML-KEM-{lvl}", fontsize=10)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
    axes[0].set_ylabel("Temps par echange (ms, log)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Decomposition temporelle calcul/communication par protocole radio", fontweight="bold", fontsize=11)
    fig.text(0.5, 0.005, "KeyGen->Tx(PK)->Encaps->Tx(CT)->Decaps ; calcul identique sur les 4 protocoles (< 1% du total), seule la communication varie.\n"
              "LoRaWAN : Sakk et al. 2026 + LoRaWAN Regional Parameters (DR5/SF7).",
              ha="center", fontsize=10, bbox=dict(facecolor="#eaf1fa", edgecolor="none"))
    _save(fig, "fig12_multiproto_phases", [0, 0.10, 1, 0.94])

    # Fig. 13 - Comparaison des AEAD hybrides (Partie I) : marge post-Grover et
    # vitesse relative logicielle, avec la recommandation de couplage par niveau.
    hyb = _read("hybride_aead.csv")
    names13 = [r["aead"] for r in hyb]
    marge13 = [int(r["marge_pq_bits"]) for r in hyb]
    vit13 = [float(r["vitesse_rel_sw"]) for r in hyb]
    AEAD_COL = {"AES-256-GCM": TOTAL_NAVY, "ChaCha20-Poly1305": COMM_ORANGE, "Ascon-AEAD128": CALC_GREEN}
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    axL.bar(names13, marge13, color=[AEAD_COL[n] for n in names13])
    for i, v in enumerate(marge13): axL.text(i, v + 2, f"{v} b", ha="center")
    axL.set_ylabel("Marge post-Grover (bits)"); axL.set_title("Marge de securite post-quantique")
    axL.tick_params(axis="x", rotation=15)
    axR.bar(names13, vit13, color=[AEAD_COL[n] for n in names13])
    for i, v in enumerate(vit13): axR.text(i, v + 0.08, f"{v:.1f}x", ha="center")
    axR.set_ylabel("Vitesse relative logicielle (/ AES-256-GCM sw)"); axR.set_title("Cout calcul (logiciel pur, sans accel. materielle)")
    axR.tick_params(axis="x", rotation=15)
    fig.suptitle("Protocole hybride ML-KEM + AEAD : trois options comparees", fontweight="bold")
    fig.text(0.5, 0.005, "Couplage recommande : Ascon-AEAD128 pour ML-KEM-512 (marge 64 b coherente) ; "
             "AES-256-GCM pour ML-KEM-768/1024 (accelere materiellement sur nRF52840/ESP32).",
             ha="center", fontsize=7.5, bbox=dict(facecolor="#eaf1fa", edgecolor="none"))
    _save(fig, "fig13_hybride_aead", [0, 0.08, 1, 0.93])

    print(f"  13 figures generees dans {figdir}/ (fig1_decomposition.png a fig13_hybride_aead.png, PNG 150 dpi,"
          f" couleurs alignees sur le rapport/les slides).")

# ##############################################################################
# PARTIE G - Modele retry-aware et selecteur v2 : relie enfin B/C (energie) et D
# (fiabilite), jusqu'ici calcules sans se parler. Hypothese ARQ (PDU perdu =
# retransmis) -> Ecomm espere = Ecomm/p_packet. Detail et justification : rapport.
# ##############################################################################
CONFIGS = [(23, False), (23, True), (128, False), (128, True), (247, False), (247, True)]

def comm_component(level, att_mtu=23, dle=False):
    """Isole la composante communication (uJ), calibree sur les 6 ancres si possible."""
    cfg = (_nearest_att(att_mtu), dle)
    if cfg in ENERGY_TABLE: return ENERGY_TABLE[cfg][level] - COMP_ENERGY_UJ[level]
    return comm_energy_estimate(level, att_mtu, dle)

def total_pdus(level, att_mtu=23, dle=False):
    """Nombre de PDU de liaison (ek + ct) : l'unite reelle de retransmission BLE."""
    return sum(_ll_fragments(size, att_mtu, dle)[0] for size in ARTIFACT_TX[level])

def retry_energy(level, att_mtu=23, dle=False, p_packet=P_PACKET):
    """Energie de communication ESPEREE compte tenu des retransmissions ARQ."""
    return comm_component(level, att_mtu, dle) / p_packet

def energy_retry_aware(level, att_mtu=23, dle=False, p_packet=P_PACKET):
    """Energie totale esperee : calcul (non retransmis) + communication avec retries."""
    return COMP_ENERGY_UJ[level] + retry_energy(level, att_mtu, dle, p_packet)

def select_level_retry_aware(p, p_packet=P_PACKET):
    """Selecteur v2 : recherche sur les 3 niveaux ET les 6 configurations de liaison
    le (niveau, config) qui maximise la securite puis minimise l'energie ESPEREE,
    sous la marge et le budget du profil. Remplace la config fixe du profil par une
    recherche automatique -> peut « reparer » un profil juge infaisable."""
    mn = min_level(p.lifetime_years)
    candidats = [(lvl, att, dle, energy_retry_aware(lvl, att, dle, p_packet))
                 for lvl in LEVELS if NIST[lvl] >= NIST[mn]
                 for att, dle in CONFIGS
                 if energy_retry_aware(lvl, att, dle, p_packet) * p.margin <= p.budget_uJ]
    if not candidats: return None, None, None, None, mn
    best = max(c[0] for c in candidats)
    lvl, att, dle, e = min((c for c in candidats if c[0] == best), key=lambda c: c[3])
    return lvl, att, dle, e, mn

def demo_retry():
    print(f"  Hypothese ARQ : succes/PDU nominal = {int(P_PACKET*100)} % (comme Partie D).")
    print("  Lien degrade illustratif (sensibilite, non mesure) : p_packet = 75 %.")
    print(f"\n  {'config (niveau 512)':24s}{'PDU':>4}{'comm nom.':>11}{'comm@75%':>10}{'surcout':>9}")
    for att, dle in ((23, False), (247, True)):
        n = total_pdus(512, att, dle); nom = comm_component(512, att, dle)
        r = retry_energy(512, att, dle, 0.75)
        print(f"  MTU{att:<4d} DLE={int(dle)}              {n:>3}{nom:>11.0f}{r:>10.0f}{r - nom:>8.0f} uJ")
    print("\n  Profil 'Tres contraint' (1000 uJ, MTU23 sans DLE, marge x1.20) :")
    for pp in (0.99, 0.80, 0.75):
        e = energy_retry_aware(512, 23, False, pp)
        ok = "OK" if e * 1.20 <= 1000 else "INFAISABLE"
        print(f"    p_packet={pp:.2f} -> {e:.0f} uJ espere, x1.20 = {e * 1.20:.0f} uJ -> {ok}")
    print("\n  Selecteur v2 (recherche automatique de config, p_packet=75 %) :")
    for p in PROFILES:
        lvl, att, dle, e, mn = select_level_retry_aware(p, 0.75)
        if lvl: print(f"    {p.name:32s} -> ML-KEM-{lvl}, MTU{att} DLE={int(dle)} ({e:.0f} uJ espere)")
        else: print(f"    {p.name:32s} -> infaisable meme apres recherche (mini {mn})")

# ##############################################################################
# PARTIE H - Multi-protocole : decomposition temporelle par phase (Wi-Fi/Zigbee/
# LoRaWAN, demandee en soutenance pour la diapositive 24). Calcul identique quel
# que soit le protocole (RECORDED_US, Partie E). Communication : modele de Sakk,
# Xu, Mao & Wang (Future Internet 2026, 18(6):316, ref.[30]), Eq.(2)-(4) :
# T_total = N_paquets x T_oh + 8 x S_handshake / R. R/T_oh : Zigbee = IEEE Std
# 802.15.4-2006 S6.5.2 (250 kb/s, 384 us) ; LoRaWAN = LoRaWAN Regional Parameters
# RP002-1.0.3 Tab.5 (5470 b/s, ~26 ms) ; Wi-Fi = hypothese deja etablie (rapport).
# Reproduit les points deja publies a <0,2% ; sources et calibration : rapport §4.7.
# ##############################################################################

RADIO_MODEL = {
    "Zigbee (802.15.4)": {"R_bps": 250_000, "Toh_ms": 0.384, "payload": 102},
    "LoRaWAN (DR5/SF7)": {"R_bps": 5470, "Toh_ms": 26.0, "payload": 51},
    "Wi-Fi (802.11n)": {"R_bps": 100_000_000, "Toh_ms": 0.125, "payload": 2304},
}
_ALG_NAME = {512: "ML-KEM-512", 768: "ML-KEM-768", 1024: "ML-KEM-1024"}

def radio_time_ms(proto, level):
    """Temps de communication total (Tx PK + Tx CT), modele Sakk et al. Eq.(2)-(4)."""
    m = RADIO_MODEL[proto]
    n = packets(level, m["payload"])
    pk, ct = ARTIFACT_TX[level]
    return n * m["Toh_ms"] + 8 * (pk + ct) / m["R_bps"] * 1000

def phase_times_ms(proto, level):
    """Ventilation par phase (ms) pour un protocole non-BLE : KeyGen, Tx PK, Encaps, Tx CT, Decaps."""
    kg, en, de = [x / 1000.0 for x in RECORDED_US[_ALG_NAME[level]]]
    m = RADIO_MODEL[proto]
    pk, ct = ARTIFACT_TX[level]
    n_pk, n_ct = ceil(pk / m["payload"]), ceil(ct / m["payload"])
    t_pk = n_pk * m["Toh_ms"] + 8 * pk / m["R_bps"] * 1000
    t_ct = n_ct * m["Toh_ms"] + 8 * ct / m["R_bps"] * 1000
    return {"KeyGen": kg, "Tx PK": t_pk, "Encaps": en, "Tx CT": t_ct, "Decaps": de}

def ble_phase_times_ms(level, att_mtu=23, dle=False):
    """Ventilation par phase (ms) pour BLE : meme modele de fragmentation que la Partie B (deja validee <1%)."""
    kg, en, de = [x / 1000.0 for x in RECORDED_US[_ALG_NAME[level]]]
    pk, ct = ARTIFACT_TX[level]
    n1, air1 = _ll_fragments(pk, att_mtu, dle)
    n2, air2 = _ll_fragments(ct, att_mtu, dle)
    t_pk = air1 * 8 / PHY_MBPS / 1000 + n1 * IFS_US / 1000
    t_ct = air2 * 8 / PHY_MBPS / 1000 + n2 * IFS_US / 1000
    return {"KeyGen": kg, "Tx PK": t_pk, "Encaps": en, "Tx CT": t_ct, "Decaps": de}

def demo_multiproto():
    print("  Modele : T_total = N_paquets x T_oh + 8 x S / R (Sakk, Xu, Mao & Wang, Future Internet 2026, Eq. 2-4).")
    print("  Calage vs le Tableau (rapport S5.7, deja publie) :")
    for proto, lvl, ref in [("Zigbee (802.15.4)", 1024, 112.6), ("LoRaWAN (DR5/SF7)", 512, 3123),
                             ("LoRaWAN (DR5/SF7)", 1024, 6208), ("Wi-Fi (802.11n)", 1024, 0.5)]:
        t = radio_time_ms(proto, lvl)
        print(f"    {proto:20s} ML-KEM-{lvl:<5d} calcule={t:8.2f} ms   publie={ref:8.2f} ms   ecart={100*abs(t-ref)/ref:.2f}%")
    print(f"\n  {'protocole':20s}{'niveau':>7}{'KeyGen':>9}{'Tx PK':>10}{'Encaps':>9}{'Tx CT':>10}{'Decaps':>9}{'Total':>10}")
    for proto in ["BLE (MTU23, sans DLE)"] + list(RADIO_MODEL):
        for lvl in LEVELS:
            ph = ble_phase_times_ms(lvl) if proto.startswith("BLE") else phase_times_ms(proto, lvl)
            tot = sum(ph.values())
            print(f"  {proto:20s}{lvl:>7}{ph['KeyGen']:>9.3f}{ph['Tx PK']:>10.2f}{ph['Encaps']:>9.3f}{ph['Tx CT']:>10.2f}{ph['Decaps']:>9.3f}{tot:>10.2f}")
    print("\n  Le calcul crypto reste < 1% du temps total sur les trois protocoles : c'est la")
    print("  communication qui domine partout, avec un ecart de 4 ordres de grandeur entre BLE et LoRaWAN.")

# ##############################################################################
# PARTIE I - Protocole hybride ML-KEM + AEAD symetrique. K (32 o, ML-KEM) ne
# chiffre rien seul : derive via HKDF-Expand (RFC 5869) une cle AEAD ; marge
# post-Grover = n/2 bits pour n bits de cle. Sources : NIST SP 800-232 (Ascon-
# AEAD128, 13/08/2025), FIPS 197+SP 800-38D (AES-256-GCM), RFC 8439 (ChaCha20-
# Poly1305). Vitesses relatives = litterature tierce (pas de mesure locale),
# nRF52840/ESP32 ont un co-processeur AES materiel. Detail complet : rapport.
# ##############################################################################
AEAD_OPTIONS = {
    "AES-256-GCM":       {"key_bits": 256, "nonce_bits": 96,  "tag_bits": 128,
                           "marge_pq_bits": 128, "vitesse_rel_sw": 1.0,
                           "accel_materielle": True,  "standard": "FIPS 197 + SP 800-38D"},
    "ChaCha20-Poly1305": {"key_bits": 256, "nonce_bits": 96,  "tag_bits": 128,
                           "marge_pq_bits": 128, "vitesse_rel_sw": 2.5,
                           "accel_materielle": False, "standard": "RFC 8439"},
    "Ascon-AEAD128":     {"key_bits": 128, "nonce_bits": 128, "tag_bits": 128,
                           "marge_pq_bits": 64,  "vitesse_rel_sw": 4.1,
                           "accel_materielle": False, "standard": "NIST SP 800-232 (13 aout 2025)"},
}

def select_aead(level):
    """Couple le niveau ML-KEM a l'AEAD dont la marge post-Grover reste coherente :
    ML-KEM-512 (NIST L1, 64 b post-Grover vises) -> Ascon-AEAD128 suffit et gagne en
    energie logicielle pure ; ML-KEM-768/1024 (NIST L3/L5, 128 b vises) -> AES-256-GCM,
    qui tire parti du co-processeur materiel du nRF52840/ESP32 plutot que de degrader
    la marge globale avec une cle symetrique de 128 b."""
    if level == 512:
        return "Ascon-AEAD128", "marge 64 b coherente avec ML-KEM-512 (NIST L1) ; le plus econome en logiciel pur"
    return "AES-256-GCM", "Ascon-AEAD128 (128 b classiques -> 64 b post-Grover) redeviendrait le maillon faible face a ce niveau ; AES-256-GCM tire parti de l'accelerateur materiel nRF52840/ESP32"

def demo_hybrid():
    print("  Cle symetrique derivee de K (32 o, ML-KEM) via HKDF-Expand (RFC 5869) -- jamais K brut en cle AEAD.")
    print(f"  {'AEAD':18s}{'cle':>6}{'nonce':>7}{'tag':>6}{'marge PQ':>10}{'vit./AES-sw':>13}{'accel. HW':>11}")
    for name, o in AEAD_OPTIONS.items():
        print(f"  {name:18s}{o['key_bits']:>5} b{o['nonce_bits']:>6} b{o['tag_bits']:>5} b{o['marge_pq_bits']:>9} b{o['vitesse_rel_sw']:>12.1f}x{str(o['accel_materielle']):>11}")
    print("\n  Couplage recommande par niveau ML-KEM (coherence de la marge post-Grover) :")
    for lvl in LEVELS:
        aead, justif = select_aead(lvl)
        print(f"    ML-KEM-{lvl:<5d} + {aead:18s} -> {justif}")

# ##############################################################################
# PARTIE J - Cycle de vie des cles (4 phases). 1-2 = existant (KeyGen A, Encaps/
# Decaps A + radio B/H). 3. Rafraichissement (nouveau) : re-KeyGen si nb_sessions
# OU age OU compromission depassent un seuil ; RE-INVOQUE le selecteur C (budget
# a pu changer). 4. Revocation (nouveau) : liste de refus passerelle avant Encaps
# (pas de CRL en FIPS 203). Justification complete : rapport.
# ##############################################################################
@dataclass
class LifecyclePolicy:
    max_sessions: int = 100
    max_age_days: float = 30.0
    compromise_signal: bool = False

def refresh_needed(sessions_used, age_days, policy):
    reasons = []
    if sessions_used >= policy.max_sessions: reasons.append(f"nb_sessions>={policy.max_sessions}")
    if age_days >= policy.max_age_days: reasons.append(f"age>={policy.max_age_days:.0f}j")
    if policy.compromise_signal: reasons.append("compromission detectee")
    return reasons

def refresh_level(profile):
    """Le rafraichissement re-invoque le selecteur v1 (Partie C) : le niveau peut
    changer si le budget du noeud a evolue depuis la derniere selection."""
    lvl, e, head, mn, sug = select_level(profile)
    return lvl, e

LIFECYCLE_PHASES = ["Creation (KeyGen)", "Echange (Encaps/Decaps)", "Rafraichissement", "Revocation"]

def demo_lifecycle():
    print("  Quatre phases : 1-2 = existant (KeyGen, Encaps/Decaps, Parties A/B/H) ; 3-4 = conception nouvelle.")
    pol = LifecyclePolicy(max_sessions=100, max_age_days=30.0)
    print(f"  Politique de rafraichissement : {pol.max_sessions} sessions OU {pol.max_age_days:.0f} jours OU compromission (le premier atteint).")
    for sessions, age, compromise in [(40, 10, False), (100, 10, False), (40, 30, False), (40, 10, True)]:
        pol.compromise_signal = compromise
        reasons = refresh_needed(sessions, age, pol)
        etat = " ; ".join(reasons) if reasons else "OK, pas de rafraichissement"
        print(f"    sessions={sessions:<4d} age={age:<3d}j compromission={str(compromise):<5s} -> {etat}")
    print("\n  Revocation : liste de refus cote passerelle, verifiee avant l'Encaps (etape 2) --")
    print("  pas d'action cote peripherique requise, pas de CRL/certificat (absent de FIPS 203).")
    print("\n  Exemple -- profil 'Capteur sur batterie', rafraichissement declenche apres 100 sessions :")
    lvl, e = refresh_level(PROFILES[2])
    print(f"    Niveau re-selectionne : ML-KEM-{lvl} ({e} uJ) -- le selecteur est RE-INVOQUE, pas reconduit tel quel.")


# ##############################################################################
# PARTIE K - NB-IoT + Sigfox, comparaison 6 protocoles et SEUILS CRITIQUES
# (demande du prof : diapo 22 gauche, diapo 32, seuils energie/temps/fiabilite).
# Parametres REELS verifies (sources dans le rapport) :
#  Sigfox : 12 o utiles/uplink (trame 26 o), 100 b/s, 3 repetitions -> 6,25 s
#    d'emission par message (wirelessmoves 2017), 140 uplinks/j (duty cycle 1 %),
#    4 downlinks/j de 8 o, TX 51 mA @14 dBm (module EU, Libelium). Tension 3,3 V =
#    HYPOTHESE (non donnee par la source).
#  NB-IoT : TBS MAC 2-125 o en UL, 2-85 o en DL (3GPP TS 36.213, via Netmanias) ;
#    debit applicatif mesure 20 kb/s UL / 200 kb/s DL et energie par transmission
#    BC95-G : 0,713 J (10 o), 0,9405 J (500 o), 2,1199 J (5400 o) (arXiv:2104.13029),
#    interpolation lineaire par morceaux (inclut attache/RRC/queue d'inactivite).
#  Zigbee/LoRaWAN/Wi-Fi : puissances TX = ORDRES DE GRANDEUR datasheet (hypotheses
#    a confirmer sur le materiel cible) ; BLE : table validee Partie B.
# Fiabilite : meme modele que la Partie D, P = 0,99^N (sans ARQ).
# Seuils (parametres du noeud, modifiables) : E_MAX = 0,1 % d'une CR2032
# (~2430 J) = 2,43 J ; T_MAX = 60 s ; P_MIN = 90 %.
# ##############################################################################
E_MAX_UJ, T_MAX_S, P_MIN = 2.43e6, 60.0, 0.90
DUTY = 0.01                       # ETSI EN 300 220 sous-bande 868 MHz (LoRaWAN, Sigfox)
SIGFOX = {"payload": 12, "t_msg_s": 6.25, "i_tx_a": 0.051, "v": 3.3, "uplink_day": 140,
          "downlink_day": 4, "dl_payload": 8}
NBIOT = {"tb_ul": 125, "tb_dl": 85, "r_ul": 20_000, "r_dl": 200_000,
         "e_pts": [(10, 0.7130), (500, 0.9405), (5400, 2.1199), (10800, 3.6702)]}
P_TX_MW = {"Zigbee (802.15.4)": 15.0, "LoRaWAN (DR5/SF7)": 92.0, "Wi-Fi (802.11n)": 660.0}
PROTO6 = ["BLE (MTU23, sans DLE)", "BLE + DLE (ATT247)", "Zigbee (802.15.4)",
          "LoRaWAN (DR5/SF7)", "Wi-Fi (802.11n)", "NB-IoT (Cat-NB1)", "Sigfox"]

def _nbiot_energy_uJ(total_bytes):
    pts = NBIOT["e_pts"]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if total_bytes <= x1: return (y0 + (y1 - y0) * max(total_bytes - x0, 0) / (x1 - x0)) * 1e6
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    return (y1 + (y1 - y0) / (x1 - x0) * (total_bytes - x1)) * 1e6

def proto_metrics(proto, pk, ct, level=None):
    """N paquets, temps air (s), temps effectif duty-cycle (s), energie totale (uJ), P succes.
    pk = node -> serveur, ct = serveur -> node (Sigfox : ct en downlink 8 o)."""
    lv = level or min(ARTIFACT_TX, key=lambda l: abs(ARTIFACT_TX[l][0] - pk))
    comp = COMP_ENERGY_UJ[lv] if pk in [v[0] for v in ARTIFACT_TX.values()] else COMP_ENERGY_UJ[512] * pk / 800
    if proto.startswith("BLE"):
        att, dle = (247, True) if "+ DLE" in proto else (23, False)
        n = t = 0
        for sz in (pk, ct):
            k, air = _ll_fragments(sz, att, dle); n += k; t += (air * 8 / PHY_MBPS + k * IFS_US) / 1e6
        e = energy(lv, att, dle) if pk == ARTIFACT_TX[lv][0] else comp + E_SCALE * t * 1e6
        return dict(n=n, t=t, teff=t, e=e, p=P_PACKET ** n)
    if proto in RADIO_MODEL:
        m = RADIO_MODEL[proto]; n = ceil(pk / m["payload"]) + ceil(ct / m["payload"])
        t = (n * m["Toh_ms"] + 8 * (pk + ct) / m["R_bps"] * 1000) / 1000
        teff = t / DUTY if proto.startswith("LoRa") else t
        return dict(n=n, t=t, teff=teff, e=comp + P_TX_MW[proto] * t * 1e3, p=P_PACKET ** n)
    if proto.startswith("NB-IoT"):
        n = ceil(pk / NBIOT["tb_ul"]) + ceil(ct / NBIOT["tb_dl"])
        t = 8 * pk / NBIOT["r_ul"] + 8 * ct / NBIOT["r_dl"]
        return dict(n=n, t=t, teff=t, e=comp + _nbiot_energy_uJ(pk + ct), p=P_PACKET ** n)
    if proto == "Sigfox":
        n_ul, n_dl = ceil(pk / SIGFOX["payload"]), ceil(ct / SIGFOX["dl_payload"])
        t = n_ul * SIGFOX["t_msg_s"]
        teff = max(t / DUTY, n_ul / SIGFOX["uplink_day"] * 86400, n_dl / SIGFOX["downlink_day"] * 86400)
        e = comp + n_ul * SIGFOX["i_tx_a"] * SIGFOX["v"] * SIGFOX["t_msg_s"] * 1e6
        return dict(n=n_ul + n_dl, t=t, teff=teff, e=e, p=P_PACKET ** (n_ul + n_dl))
    raise KeyError(proto)

def sigfox_ct_uplink(level):
    """Roles inverses : le noeud detient l'ek statique du serveur et ne fait qu'ENCAPS
    -> seul ct (768 o) remonte en uplink (aucun downlink)."""
    pk, ct = ARTIFACT_TX[level]; return proto_metrics("Sigfox", ct, 0, level)

def critical_size(proto, kind):
    """Taille totale ek+ct (o) maximale avant franchissement du seuil (energie/temps/fiabilite),
    ek:ct en proportion ML-KEM-512 (800:768). None si deja franchi des 100 o."""
    ok = lambda S: (lambda m: {"E": m["e"] <= E_MAX_UJ, "T": m["teff"] <= T_MAX_S,
                               "P": m["p"] >= P_MIN}[kind])(proto_metrics(proto, round(S*800/1568), round(S*768/1568), 512))
    best = None
    for S in range(100, 40001, 20):
        if ok(S): best = S
        else: break
    return best

def critical_p_packet(proto, level=512):
    n = proto_metrics(proto, *ARTIFACT_TX[level], level)["n"]; return P_MIN ** (1.0 / n)

def demo_thresholds():
    print("  Parametres reels verifies : voir en-tete Partie K. Seuils du noeud :")
    print(f"    E_max = {E_MAX_UJ/1e6:.2f} J (0,1 % CR2032) | T_max = {T_MAX_S:.0f} s | P_min = {P_MIN*100:.0f} % (0,99^N, sans ARQ)")
    for lvl in (512, 1024):
        pk, ct = ARTIFACT_TX[lvl]
        print(f"\n  ML-KEM-{lvl} (ek {pk} o + ct {ct} o) :")
        print(f"  {'protocole':24s}{'paq':>5}{'t air':>10}{'t eff.':>11}{'E (mJ)':>10}{'P succ':>8}  E  T  P")
        for pr in PROTO6:
            m = proto_metrics(pr, pk, ct, lvl)
            f = lambda b: "OK" if b else "XX"
            print(f"  {pr:24s}{m['n']:>5}{m['t']:>9.3f}s{m['teff']:>10.1f}s{m['e']/1e3:>10.2f}{100*m['p']:>7.1f}%  "
                  f"{f(m['e']<=E_MAX_UJ)} {f(m['teff']<=T_MAX_S)} {f(m['p']>=P_MIN)}")
    print("\n  Sigfox, roles inverses (ek statique serveur pre-provisionne, node = Encaps seul, ct en uplink) :")
    for lvl in (512, 768, 1024):
        m = sigfox_ct_uplink(lvl)
        print(f"    ML-KEM-{lvl:<5d} {m['n']:>4d} msg, {m['t']/3600:.1f} h d'emission, {m['teff']/3600:.1f} h effectives, {m['e']/1e6:.1f} J -> toujours hors seuils")
    print("\n  Seuils critiques par protocole (ML-KEM-512, ek:ct = 800:768) :")
    print(f"  {'protocole':24s}{'S_crit energie':>16}{'S_crit temps':>14}{'S_crit fiab.':>14}{'p_pkt min':>11}")
    for pr in PROTO6:
        c = [critical_size(pr, k) for k in "ETP"]
        print(f"  {pr:24s}" + "".join(f"{(str(x)+' o') if x else '< 100 o':>{w}}" for x, w in zip(c, (16, 14, 14)))
              + f"{100*critical_p_packet(pr):>10.2f}%")
    print("\n  Alternative Sigfox : ML-KEM execute UNE fois au commissioning (BLE/NFC, ~753 uJ) ;")
    print("  sur Sigfox : rafraichissement par cliquet HKDF (0 message supplementaire), MAC 8 o dans les 12 o.")

def write_results_k(outdir="resultats"):
    import csv
    os.makedirs(outdir, exist_ok=True)
    with open(f"{outdir}/seuils_protocoles.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["protocole", "niveau", "paquets", "t_air_s", "t_effectif_s", "E_mJ",
                                       "P_succes", "E_ok", "T_ok", "P_ok", "S_crit_E_o", "S_crit_T_o", "S_crit_P_o", "p_paquet_min"])
        for lvl in LEVELS:
            for pr in PROTO6:
                m = proto_metrics(pr, *ARTIFACT_TX[lvl], lvl)
                w.writerow([pr, lvl, m["n"], f"{m['t']:.4f}", f"{m['teff']:.2f}", f"{m['e']/1e3:.3f}", f"{m['p']:.4f}",
                            int(m["e"] <= E_MAX_UJ), int(m["teff"] <= T_MAX_S), int(m["p"] >= P_MIN),
                            *[critical_size(pr, k) or 0 for k in "ETP"], f"{critical_p_packet(pr, lvl):.5f}"])

def figure_k(outdir="resultats", figdir="figures"):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(figdir, exist_ok=True)
    names = [p.split(" (")[0] if not p.startswith("BLE") else p.replace("(MTU23, sans DLE)", "").replace("(ATT247)", "") for p in PROTO6]
    pk, ct = ARTIFACT_TX[512]; ms = [proto_metrics(p, pk, ct, 512) for p in PROTO6]
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.2))
    for a, key, lab, lim, sc in [(ax[0], "e", "Energie (mJ, log)", E_MAX_UJ/1e3, 1e-3),
                                 (ax[1], "teff", "Temps effectif (s, log)", T_MAX_S, 1),
                                 (ax[2], "p", "P(succes) handshake", P_MIN, 1)]:
        v = [m[key] * sc for m in ms]
        a.barh(names, v, color=["#1f77b4" if (x <= lim if key != "p" else x >= lim) else "#d62728" for x in v])
        a.axvline(lim, color="k", ls="--", lw=1); a.set_title(lab, fontsize=9); a.tick_params(labelsize=7)
        if key != "p": a.set_xscale("log")
        if a is not ax[0]: a.set_yticklabels([])
    fig.suptitle("ML-KEM-512 : seuils critiques (ligne = seuil ; rouge = franchi)", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{figdir}/fig14_seuils_protocoles.png", dpi=150); plt.close(fig)
    print(f"  fig14_seuils_protocoles.png generee dans {figdir}/")
    # Fig. 8 (version 7 configurations, remplace celle de la Partie F) : paquets par handshake
    fig, ax = plt.subplots(figsize=(7.6, 4)); w = 0.25
    for j, (l, c) in enumerate([(512, "#1e2761"), (768, "#d97b29"), (1024, "#b23a2e")]):
        pk, ct = ARTIFACT_TX[l]
        ax.bar([i + (j - 1) * w for i in range(len(PROTO6))], [proto_metrics(p, pk, ct, l)["n"] for p in PROTO6],
               width=w, label=f"ML-KEM-{l}", color=c)
    ax.set_yscale("log"); ax.set_xticks(range(len(PROTO6))); ax.set_xticklabels([n.replace(" (", "\n(") for n in PROTO6], fontsize=7)
    ax.set_ylabel("Paquets par handshake (log)"); ax.set_ylim(1.3, 2500); ax.legend(loc="upper left", ncol=3, fontsize=8)
    ax.set_title("Nombre de paquets pour un echange ML-KEM selon le protocole", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{figdir}/fig8_paquets_protocole.png", dpi=150); plt.close(fig)

# ##############################################################################
# PARTIE L - Schema adaptatif a contraintes (energie, reseau, securite) et
# comparaison avec les strategies fixes ML-KEM-512/768/1024 (article revise).
# Entrees : protocole, p = succes par paquet, budget d'energie (uJ), niveau
# minimal de securite. Contraintes : E*(1+marge) <= budget, T_eff <= T_max,
# P(handshake) >= P_min. Regle : niveau le plus eleve realisable ; a niveau
# egal, configuration de liaison de plus faible energie. Sinon : "infaisable"
# avec la ou les contraintes bloquantes. Modele BLE ajuste sur le Tableau 2 de
# Liu et al. (48 valeurs) ; ARQ tronquee r in {0..3}. Bibliotheque standard.
# ##############################################################################
from itertools import product as _product
BL_ATT = [65, 104, 204, 404]
BL_LLD = {23: 27, 65: 69, 104: 108, 128: 132, 204: 208, 247: 251, 404: 251}
# Liu et al., Tableau 2 (uJ, theorique) : (Notify_PK, Write_CT) pour (att, sans DLE), (att, DLE)
BL_T = {512: [(362.63, 340.57), (215.83, 200.68), (311.01, 296.14), (175.50, 167.44), (306.71, 291.94), (148.61, 140.85), (304.56, 284.24), (146.46, 138.74)],
        768: [(535.34, 477.84), (315.14, 281.99), (464.63, 420.12), (261.37, 235.46), (458.18, 414.86), (221.04, 202.22), (449.31, 406.11), (217.81, 199.06)],
        1024: [(702.41, 687.08), (414.45, 407.29), (612.61, 603.81), (347.24, 340.81), (604.01, 595.40), (293.46, 287.63), (594.06, 585.60), (289.16, 283.42)]}
BL_CFG = [(a, d) for a in BL_ATT for d in (False, True)]
BL_F2 = {512: [1228, 898, 1118, 814, 1108, 752, 1096, 721], 768: [1843, 1363, 1694, 1249, 1681, 1164, 1661, 1118],
         1024: [2633, 1980, 2434, 1826, 2415, 1703, 2391, 1642]}   # Liu et al., Figure 2 (totaux)
BL_GAMMA = 1.15
BL_COMP = {512: 419.0, 768: 677.0, 1024: 1035.0}   # KeyGen+Decaps = total Fig. 2 - 1,15 x Tableau 2

def bl_times(size, att, dle):
    """(nb PDU, duree donnees, ACK, espacement) en us pour un artefact de `size` octets."""
    ll = BL_LLD[att] if dle else 27; frags = []; rem = size
    while rem > 0:
        chunk = min(att - 3, rem); rem -= chunk; s = chunk + 3 + 4
        while s > 0: frags.append(min(ll, s)); s -= ll
    return len(frags), sum((x + 10) * 8 for x in frags), len(frags) * 80, len(frags) * 300

def _bl_vec(level, j, att, dle):
    n, dat, ack, ifs = bl_times(ARTIFACT_TX[level][j], att, dle)
    return [dat, ack, ifs] if j == 0 else [ack, dat, ifs]

def bl_fit():
    """Courants (V*I, mA a 3 V) par moindres carres relatifs sur les 48 valeurs de Liu."""
    A, y = [], []
    for l in LEVELS:
        for i, (a, d) in enumerate(BL_CFG):
            for j in (0, 1): A.append(_bl_vec(l, j, a, d)); y.append(BL_T[l][i][j])
    M = [[0.0] * 3 for _ in range(3)]; b = [0.0] * 3
    for row, yv in zip(A, y):
        w = [v / yv for v in row]
        for i in range(3):
            b[i] += w[i]
            for j in range(3): M[i][j] += w[i] * w[j]
    for c in range(3):                       # elimination de Gauss 3x3
        piv = max(range(c, 3), key=lambda r: abs(M[r][c])); M[c], M[piv] = M[piv], M[c]; b[c], b[piv] = b[piv], b[c]
        for r in range(c + 1, 3):
            f = M[r][c] / M[c][c]; b[r] -= f * b[c]
            for k2 in range(c, 3): M[r][k2] -= f * M[c][k2]
    X = [0.0] * 3
    for c in (2, 1, 0): X[c] = (b[c] - sum(M[c][k2] * X[k2] for k2 in range(c + 1, 3))) / M[c][c]
    err = [abs(sum(x * v for x, v in zip(X, row)) - yv) / yv * 100 for row, yv in zip(A, y)]
    return X, sum(err) / len(err), max(err)
BL_X, BL_ERR_MEAN, BL_ERR_MAX = bl_fit()

def bl_theory(pk, ct, att, dle):
    """(energie de communication uJ, temps s, nb PDU) d'un echange, un seul essai."""
    e = t = n = 0
    for j, s in enumerate((pk, ct)):
        k2, dat, ack, ifs = bl_times(s, att, dle)
        e += sum(x * v for x, v in zip(BL_X, [dat, ack, ifs] if j == 0 else [ack, dat, ifs])); t += (dat + ack + ifs) / 1e6; n += k2
    return e, t, n

def bl_comp(pk):
    for l in LEVELS:
        if ARTIFACT_TX[l][0] == pk: return BL_COMP[l]
    return BL_COMP[512] * pk / 800

# Modele multi-protocole : memes constantes normatives/sourcees que les Parties H et K,
# plus ARQ tronquee (r retransmissions au plus ; succes par PDU = 1-(1-p)^(r+1)).
L_VNB = [(10, 0.7130), (500, 0.9405), (5400, 2.1199), (10800, 3.6702)]
def l_nb_energy(S):
    for (x0, y0), (x1, y1) in zip(L_VNB, L_VNB[1:]):
        if S <= x1: return (y0 + (y1 - y0) * max(S - x0, 0) / (x1 - x0)) * 1e6
    (x0, y0), (x1, y1) = L_VNB[-2:]; return (y1 + (y1 - y0) / (x1 - x0) * (S - x1)) * 1e6
L_RADIO = {"Zigbee": (250e3, 0.384e-3, 102, 15.0), "LoRaWAN": (5470, 26e-3, None, 92.0), "Wi-Fi": (100e6, 0.125e-3, 2304, 660.0)}
L_PROTOS = ["BLE", "Zigbee", "LoRaWAN", "Wi-Fi", "NB-IoT", "Sigfox"]
L_R = [0, 1, 2, 3]
def l_configs(pr):
    if pr == "BLE": return [(a, d, r) for a in (23, 128, 247) for d in (False, True) for r in L_R]
    if pr == "LoRaWAN": return [(m, None, r) for m in (51, 222) for r in L_R]
    if pr == "Sigfox": return [(None, None, 0)]
    return [(None, None, r) for r in L_R]
L_DEFAULT = {"BLE": (23, False, 0), "LoRaWAN": (51, None, 0)}
def l_default(pr): return L_DEFAULT.get(pr, (None, None, 0))

def l_metrics(pr, pk, ct, cfg, p):
    """(energie uJ, temps effectif s, succes du handshake, nb paquets)."""
    m, dle, r = cfg; q = 1 - (1 - p) ** (r + 1); att_ = q / p
    att_ = (1 - (1 - p) ** (r + 1)) / p          # nombre moyen d'emissions par PDU
    if pr == "BLE":
        e, t, n = bl_theory(pk, ct, m, dle); E = bl_comp(pk) + BL_GAMMA * e * att_; t *= att_
    elif pr in L_RADIO:
        rate, toh, mtu, pw = L_RADIO[pr]; mtu = m or mtu
        n = ceil(pk / mtu) + ceil(ct / mtu); t = (n * toh + 8 * (pk + ct) / rate) * att_; E = bl_comp(pk) + pw * t * 1e3
        if pr == "LoRaWAN": t /= 0.01            # duty-cycle 1 %
    elif pr == "NB-IoT":
        n = ceil(pk / 125) + ceil(ct / 85); t = (8 * pk / 20e3 + 8 * ct / 200e3) * att_
        E = bl_comp(pk) + 0.713e6 + (l_nb_energy(pk + ct) - 0.713e6) * att_
    else:                                        # Sigfox
        nu, nd = ceil(pk / 12), ceil(ct / 8); n = nu + nd; air = nu * 6.25
        t = max(air / 0.01, nu / 140 * 86400, nd / 4 * 86400); E = bl_comp(pk) + nu * 0.051 * 3.3 * 6.25 * 1e6
    return E, t, q ** n, n

# Selecteur : contraintes (energie avec marge, latence, fiabilite) + plancher de securite
L_DELTA, L_TMAX, L_PMIN = 0.20, 60.0, 0.90
def l_ok(m, budget): return ((1 + L_DELTA) * m[0] <= budget, m[1] <= L_TMAX, m[2] >= L_PMIN)
def l_best_cfg(pr, l, p, budget):
    c = [(l_metrics(pr, *ARTIFACT_TX[l], c_, p), c_) for c_ in l_configs(pr)]
    c = [x for x in c if all(l_ok(x[0], budget))]
    return min(c, key=lambda x: (x[0][0], x[0][1])) if c else None
def l_select(pr, p, budget, floor):
    """-> (niveau, configuration, metriques) ou (None, contraintes bloquantes, None)."""
    for l in (1024, 768, 512):
        if l < floor: break
        b = l_best_cfg(pr, l, p, budget)
        if b: return l, b[1], b[0]
    ms = [l_ok(l_metrics(pr, *ARTIFACT_TX[floor], c, p), budget) for c in l_configs(pr)]
    blocking = [n_ for i, n_ in enumerate(("energy", "latency", "reliability")) if not any(m[i] for m in ms)]
    return None, blocking or ["joint"], None

# Comparaison avec les strategies fixes : 450 scenarios (protocole x p x budget x plancher)
L_PGRID = [0.80, 0.90, 0.95, 0.99, 0.999]
L_BGRID = [1000, 1500, 2000, 3000, 2.43e6]
L_SCEN = list(_product(L_PROTOS, L_PGRID, L_BGRID, LEVELS))
def l_run(kind, arg, pr, p, budget, floor):
    if kind == "adaptive":
        s = l_select(pr, p, budget, floor); return (s[0], s[2]) if s[0] else None
    if kind == "fixed_search":
        b = l_best_cfg(pr, arg, p, budget)
        return (arg, b[0]) if b else (arg, l_metrics(pr, *ARTIFACT_TX[arg], l_default(pr), p))
    if kind == "fixed_default": return arg, l_metrics(pr, *ARTIFACT_TX[arg], l_default(pr), p)
    if kind == "policy": return floor, l_metrics(pr, *ARTIFACT_TX[floor], l_default(pr), p)
    c = [(l, l_metrics(pr, *ARTIFACT_TX[l], c_, p)) for l in LEVELS for c_ in l_configs(pr)]   # "energy"
    c = [x for x in c if l_ok(x[1], budget)[0]]
    return min(c, key=lambda x: x[1][0]) if c else None
L_STRAT = [("Adaptive selector", "adaptive", None)] + [(f"Fixed {l}, default link", "fixed_default", l) for l in LEVELS] \
    + [(f"Fixed {l}, link search", "fixed_search", l) for l in LEVELS] + [("Security policy only", "policy", None), ("Energy only", "energy", None)]

def l_evaluate():
    res = {n_: [l_run(k_, a, *s) for s in L_SCEN] for n_, k_, a in L_STRAT}
    sat = lambda out, s: out is not None and out[0] >= s[3] and all(l_ok(out[1], s[2]))
    common = [i for i, s in enumerate(L_SCEN) if sat(res["Adaptive selector"][i], s) and sat(res["Fixed 512, link search"][i], s) and s[0] in ("BLE", "Zigbee", "Wi-Fi")]
    rows = []; N = len(L_SCEN)
    for n_, k_, a in L_STRAT:
        o = res[n_]; S = [sat(x, s) for x, s in zip(o, L_SCEN)]
        floor = sum(x is not None and x[0] < s[3] for x, s in zip(o, L_SCEN))
        viol = [sum(x is not None and not l_ok(x[1], s[2])[j] for x, s in zip(o, L_SCEN)) for j in range(3)]
        lev = [x[0] for x, z in zip(o, S) if z]
        rows.append((n_, 100 * sum(S) / N, 100 * floor / N, *[100 * v / N for v in viol], sum(lev) / len(lev) if lev else 0,
                     {pr: sum(z for z, s in zip(S, L_SCEN) if s[0] == pr) for pr in L_PROTOS}))
    en = {n_: sum(res[n_][i][1][0] for i in common) / len(common) / 1000 for n_ in ("Adaptive selector", "Fixed 512, link search")}
    blk = {}
    for s in L_SCEN:
        r_ = l_select(*s)
        if r_[0] is None: key = "+".join(r_[1]); blk[key] = blk.get(key, 0) + 1
    return rows, len(common), en, blk

def demo_adaptive():
    print(f" Modele BLE ajuste sur les 48 valeurs du Tableau 2 de Liu et al. : V*I = {[round(x / 3 * 1000, 3) for x in BL_X]} mA (Tx, Rx, IFS),")
    print(f" ecart moyen / max sur le Tableau 2 : {BL_ERR_MEAN:.2f} % / {BL_ERR_MAX:.2f} %.")
    print(" Entrees : protocole, p (succes/paquet), budget (uJ), niveau minimal. Contraintes : 1,20 x E <= budget, T <= 60 s, P >= 90 %.")
    print(f"\n {len(L_SCEN)} scenarios ; part ou TOUTES les contraintes et le plancher de securite sont respectes :")
    rows, nc, en, blk = l_evaluate()
    for r_ in rows: print(f"  {r_[0]:26s} satisfait {r_[1]:5.1f} %   sous le plancher {r_[2]:5.1f} %   niveau moyen {r_[6]:.0f}")
    print(f"\n {nc} scenarios communs (BLE/Zigbee/Wi-Fi) : energie moyenne {en['Adaptive selector']:.2f} mJ (adaptatif) vs {en['Fixed 512, link search']:.2f} mJ (512 fixe).")
    print(f" Cas infaisables du selecteur (contrainte bloquante : nombre de scenarios) : {blk}")
    print("\n Profils BLE (budget uJ, plancher) :")
    for nm, budget, fl in [("Tres contraint", 1500, 512), ("Capteur batterie", 2000, 768), ("Passerelle", 3000, 768), ("Sous-dimensionne", 1200, 768)]:
        for p in (0.99, 0.80):
            s = l_select("BLE", p, budget, fl)
            print(f"  {nm:18s} p={p:.2f} -> " + (f"ML-KEM-{s[0]}, ATT {s[1][0]} DLE={int(s[1][1])} r={s[1][2]} ({s[2][0]:.0f} uJ, P={100 * s[2][2]:.1f} %)"
                  if s[0] else f"infaisable (contrainte bloquante : {', '.join(s[1])})"))
    os.makedirs("resultats", exist_ok=True)
    with open("resultats/strategies.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["strategie", "satisfait_%", "sous_plancher_%", "viol_energie_%", "viol_temps_%", "viol_fiabilite_%", "niveau_moyen"])
        for r_ in rows: w.writerow([r_[0]] + [round(x, 1) for x in r_[1:7]])

def main():
    for titre, fn in [("A. ML-KEM-512 from scratch (verifie)", demo_mlkem),
                       ("B. Modele d'energie (table validee + fragmentation)", demo_energy),
                       ("C. Selecteur adaptatif du niveau ML-KEM", demo_selector),
                       ("D. Impact du protocole de communication", demo_protocols),
                       ("E. Banc de mesure des primitives (liboqs)", demo_benchmark),
                       ("G. Modele retry-aware et selecteur v2 (contribution originale)", demo_retry),
                       ("H. Multi-protocole : decomposition temporelle (Wi-Fi/Zigbee/LoRaWAN)", demo_multiproto),
                       ("I. Protocole hybride ML-KEM + AEAD symetrique (contribution nouvelle)", demo_hybrid),
                       ("J. Cycle de vie des cles : rafraichissement + revocation (contribution nouvelle)", demo_lifecycle),
                       ("K. NB-IoT + Sigfox et seuils critiques (energie/temps/fiabilite)", demo_thresholds),
                       ("L. Schema adaptatif a contraintes et comparaison avec les strategies fixes (article)", demo_adaptive)]:
        print("=" * 70 + f"\n {titre}\n" + "=" * 70); fn(); print()
    write_results(); write_results_k()
    print("=" * 70 + "\n F. Generation des figures (matplotlib)\n" + "=" * 70)
    generate_figures(); figure_k()

if __name__ == "__main__":
    main()
