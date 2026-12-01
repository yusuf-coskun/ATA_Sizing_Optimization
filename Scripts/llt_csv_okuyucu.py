"""Geometri/Re/alpha tabanli LLT CSV okuyucusu. Alt sinir kabulleri raporlanir.
Flapli kanat Re<150000 ise 150000 satiri kullanilir; flapsiz alt sinir reddedilir.
strict_re=True alt sinir kabullerini reddeder; aralik ici interpolasyona izin verir.
HT/VT alt sinirlarinin altinda en dusuk mevcut katsayilar kullanilir ve raporlanir.
Polar üst sınırı dışı kuyruk noktaları yüklenir, ancak kullanımda LLTError verir.
"""
from __future__ import annotations
import csv
import math
import re
from pathlib import Path


class LLTError(ValueError):
    status = 'llt_csv_hatasi'


def num(row, key):
    try:
        value = float(row[key])
    except (ValueError, TypeError, KeyError) as exc:
        raise LLTError(f'LLT CSV: eksik/gecersiz {key}') from exc
    if not math.isfinite(value):
        raise LLTError(f'LLT CSV: sonlu olmayan {key}')
    return value


def profile(row):
    return Path(str(row.get('kanat_airfoil') or row.get('profil') or '')).stem.lower().strip()


GEOMETRY = {'b_w_m':'b_w_m', 'AR_w':'AR_w', 'S_w_m2':'S_w_m2',
            'c_w_m':'c_root_w_m', 'c_HT_m':'c_root_HT_m', 'S_HT_m2':'S_HT_m2',
            'c_VT_m':'c_root_VT_m', 'S_VT_m2':'S_VT_m2'}
CONSTANTS = ('Re_aday','e_oswald','CL_alpha_3d_per_deg','alpha_L0_deg',
             'alpha_stall_2d_deg','CL_max_3d_tahmini','Re_HT','CL_alpha_HT_per_deg',
             'e_HT','alpha_stall_HT_deg','CL_max_HT','Re_VT','CL_alpha_VT_per_deg','e_VT')

VLM_AERO_MODELI = 'vlm_tek_egri_v3'
VLM_CDI_MODELI = 'vlm_cl_e'
VLM_CDI_BIRLESIK = 'vspaero_birlesik_cdi'
BIRLESIK_KUVVET_KAPSAMLARI = ('kanat_ht', 'kanat_govde_ht')
BIRLESIK_YUK_ALANLARI = ('CL_HT_kanat_ref', 'CDi_HT_kanat_ref', 'CL_toplam', 'CDi_toplam')
ESKI_LLT_CDI_ALANLARI = ('CDi_inv', 'CDi_0', 'CDi_k1', 'CDi_k2', 'e_oswald_etkin')
LLT_K_FUS = 0.995
LLT_K_VISC = 0.007

EK_GEOMETRI = {
    'c_tip_w_m': ('c_tip_w_m',), 'b_HT_m': ('b_HT_m',), 'h_VT_m': ('h_VT_m',),
    'tail_arm_m': ('tail_arm_m',), 'govde_D_m': ('govde_D_m', 'D_govde_m'),
    'govde_L_m': ('govde_L_toplam_m', 'govde_L_m', 'govde_uzunlugu_m', 'L_govde_m'),
    'flap_ic_y_m': ('flap_ic_y_m', 'flap_ic_y'), 'flap_acisi_deg': ('flap_acisi_deg',),
    'flap_veter_orani': ('flap_veter_orani',),
}


TAIL_COEFFICIENTS = {
    'HT': ('CL_alpha_HT_per_deg', 'e_HT', 'alpha_stall_HT_deg', 'CL_max_HT'),
    'VT': ('CL_alpha_VT_per_deg', 'e_VT'),
}


def tail_unavailable(row):
    """Yalnız üreticinin açıkça kapsam dışı işaretlediği boşluklara izin ver."""
    missing = set()
    reasons = []
    for part, fields in TAIL_COEFFICIENTS.items():
        if row.get('Re_'+part+'_durumu') != 'polar_araligi_disinda':
            continue
        if any(row.get(field) not in (None, '') for field in fields):
            raise LLTError(f'LLT CSV: {part} kapsam disi durumuyla katsayilar celisiyor.')
        missing.update(fields)
        reasons.append(f'{part} Re={num(row, "Re_"+part):g}: polar_araligi_disinda')
    return missing, '; '.join(reasons)


def same_value(left, right):
    if left is None or right is None:
        return left is right
    return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-10)


def text_field(row, key):
    value = row.get(key)
    return value.strip().lower() if isinstance(value, str) else ''


def ek_geometri(row):
    return {
        alan: num(row, kaynak)
        for alan, kaynaklar in EK_GEOMETRI.items()
        if (kaynak := next((ad for ad in kaynaklar if row.get(ad) not in (None, '')), None)) is not None
    }


def cdi_cl_e(cl, ar, e):
    if not all(math.isfinite(x) for x in (cl, ar, e)) or ar <= 0.0 or e <= 0.0:
        raise LLTError('CDi icin sonlu CL ve pozitif AR/e gerekli.')
    return cl**2 / (math.pi * ar * e)


def kanat_cdi_hesapla(wing_eff, cl_w, alpha_deg, arw, phi_d):
    """Aynı geometri ve Re'de eşleşen kanat modelinin CDi değerini döndür."""
    if wing_eff.get('cdi_modeli') == VLM_CDI_BIRLESIK:
        return phi_d * _at(wing_eff['cdi_curve'], alpha_deg), VLM_CDI_BIRLESIK
    if wing_eff.get('cdi_modeli') == VLM_CDI_MODELI:
        return phi_d * cdi_cl_e(cl_w, arw, wing_eff['e']), VLM_CDI_MODELI
    if wing_eff.get('cdi_inv_curve'):
        cdi_inv = _at(wing_eff['cdi_inv_curve'], alpha_deg)
        return phi_d * (cdi_inv / LLT_K_FUS) + LLT_K_VISC * cl_w**2, 'kesit_tanimli_llt'
    return phi_d * cdi_cl_e(cl_w, arw, wing_eff['e']), 'oswald_fallback'


def kuyruk_aci_araligi(tail, incidence):
    if 'cl_curve' in tail:
        if not math.isclose(tail['oturma_deg'], incidence, abs_tol=1e-6):
            raise LLTError(f'Birlesik VLM kuyruk oturmasi {tail["oturma_deg"]:g}°, fazda {incidence:g}° istendi.')
        return min(tail['cl_curve']), max(tail['cl_curve'])
    return tail['alpha_min'] - incidence, tail['alpha_max'] - incidence


def kuyruk_cl_hesapla(tail, alpha, incidence):
    if 'cl_curve' in tail:
        kuyruk_aci_araligi(tail, incidence)
        return _at(tail['cl_curve'], alpha)
    return tail['slope'] * (alpha + incidence)


def kuyruk_cdi_hesapla(tail, cl_ht, alpha, ar_ht, alan_orani, phi_d=1.0):
    """Yatay kuyruk CDi'sini kanat referans alanında döndür."""
    if 'cdi_ref_curve' in tail:
        return phi_d * _at(tail['cdi_ref_curve'], alpha)
    return phi_d * alan_orani * cdi_cl_e(cl_ht, ar_ht, tail['e'])


class LLTTable:
    def __init__(self, rows, source='LLT CSV', flapped=False):
        self.source, self.flapped, self.errors = str(source), flapped, []
        groups = {}
        for row in rows:
            model = text_field(row, 'aero_modeli')
            vlm = model == VLM_AERO_MODELI
            geometry_id = text_field(row, 'vlm_geometri_id')
            if (geometry_id or Path(self.source).name.lower().startswith('vlm_') or model.startswith('vlm_')) and not vlm:
                raise LLTError('Eski VLM LLT tablosu: CL/CDi modeliyle yeniden uretin.')
            kapsam = text_field(row, 'kuvvet_kapsami') if vlm else 'ayri_kanat_kuyruk'
            birlesik = kapsam in BIRLESIK_KUVVET_KAPSAMLARI
            if vlm and not birlesik and kapsam not in ('kanat', 'kanat_govde'):
                raise LLTError('LLT CSV: VLM kuvvet kapsami eksik/gecersiz.')
            key = (profile(row),) + tuple(round(num(row,k),9) for k in GEOMETRY)
            if not key[0]: raise LLTError('LLT CSV: profil adi eksik.')
            if flapped:
                key += (str(row.get('flap_airfoil','')).strip().lower(),round(num(row,'b_flap_m'),9))
            missing, unavailable = tail_unavailable(row)
            v = {k:None if k in missing else num(row,k) for k in CONSTANTS}
            for k in CONSTANTS:
                if k not in ('alpha_L0_deg','alpha_stall_2d_deg','alpha_stall_HT_deg') and v[k] is not None and v[k]<=0:
                    raise LLTError(f'LLT CSV: {k} pozitif olmali.')
            used = num(row,'Re_VT_kullanilan') if row.get('Re_VT_kullanilan') not in (None,'') else v['Re_VT']
            if used<=0: raise LLTError('Gecersiz Re_VT_kullanilan.')
            v['Re_VT_kullanilan']=used
            ht_used = num(row,'Re_HT_kullanilan') if row.get('Re_HT_kullanilan') not in (None,'') else v['Re_HT']
            if ht_used<=0: raise LLTError('Gecersiz Re_HT_kullanilan.')
            v['Re_HT_kullanilan']=ht_used
            # Her satir ayni hizdaki kanat ve kuyruklari temsil etmeli.
            for part in ('HT','VT'):
                if not math.isclose(v['Re_'+part]/v['Re_aday'],num(row,'c_'+part+'_m')/num(row,'c_w_m'),rel_tol=1e-5):
                    raise LLTError('Kanat/kuyruk Reynolds ve kord oranlari uyusmuyor.')
            base_id = text_field(row, 'temel_aday_id')
            extra = ek_geometri(row)
            key += (geometry_id, '' if geometry_id else base_id, tuple(sorted(extra.items())))
            group=groups.setdefault(key,{'row':dict(row),'nodes':{},
                                         'geometry_id':geometry_id,'configuration_ids':set(),
                                         'base_ids':set(),'extra':extra,'vlm':vlm,'kapsam':kapsam})
            if group['vlm'] != vlm or group['kapsam'] != kapsam:
                raise LLTError('Ayni geometri icin farkli aerodinamik modeller veya kuvvet kapsamlari karistirilamaz.')
            if base_id:
                group['base_ids'].add(base_id)
            configuration_id = text_field(row, 'konfigurasyon_id')
            if configuration_id:
                group['configuration_ids'].add(configuration_id)
            node=group['nodes'].setdefault(v['Re_aday'],{'row':dict(row),'values':v,'curve':{},
                                                       'cdi_inv_curve':{},'birlesik_yukler':{},'unavailable':unavailable})
            if node['unavailable'] != unavailable:
                raise LLTError('Ayni geometri/Re icin celisen kuyruk kapsam durumu.')
            for k,value in v.items():
                if not same_value(value,node['values'][k]):
                    raise LLTError(f'Ayni geometri/Re icin celisen {k}')
            angle,cl=num(row,'alpha_deg'),num(row,'CL')
            if not birlesik and cl > v['CL_max_3d_tahmini'] + 2e-5:
                raise LLTError('LLT CSV: CL, ayni satirin CLmax degerini asiyor.')
            if vlm:
                if any(row.get(k) not in (None, '') for k in ESKI_LLT_CDI_ALANLARI):
                    raise LLTError('LLT CSV: VLM satirinda eski LLT CDi alanlari bulunamaz.')
                if text_field(row, 'CDi_modeli') != (VLM_CDI_BIRLESIK if birlesik else VLM_CDI_MODELI):
                    raise LLTError('LLT CSV: VLM CDi modeli eksik/gecersiz.')
                if not birlesik and any(row.get(k) not in ('', None) for k in (*BIRLESIK_YUK_ALANLARI, 'HT_oturma_deg')):
                    raise LLTError('LLT CSV: ayri kapsamda birlesik VLM yukleri bulunamaz.')
                if not birlesik and not math.isclose(num(row, 'CDi_kanat'), cdi_cl_e(cl, num(row, 'AR_w'), v['e_oswald']),
                                    rel_tol=2e-6, abs_tol=2e-7):
                    raise LLTError('LLT CSV: VLM CDi, ayni satirin CL/AR/e modeliyle uyusmuyor.')
                if any(row.get(k) not in (None, '') for k in ('CL_flapsiz_kisim','CL_flapli_kisim','CL_kanat')):
                    raise LLTError('LLT CSV: VLM modelinde eski flap bileseni CL alanlari bulunamaz.')
                for k, ana in (('CL_alpha_3d_kanat_per_deg','CL_alpha_3d_per_deg'),
                               ('e_oswald_kanat','e_oswald')):
                    if row.get(k) not in (None, '') and not math.isclose(num(row,k),v[ana],abs_tol=2e-6):
                        raise LLTError(f'LLT CSV: {k} ana kanat modeliyle uyusmuyor.')
                numpy_curve = row.get('CL_VLM_cos_alpha') not in (None, '')
                expected_stall = (num(row, 'alpha_stall_VLM_deg') if numpy_curve else
                                  v['alpha_L0_deg'] + v['CL_max_3d_tahmini'] / v['CL_alpha_3d_per_deg'])
                if not math.isclose(v['alpha_stall_2d_deg'], expected_stall, abs_tol=2e-3):
                    raise LLTError('LLT CSV: stall acisi, egim/alpha_L0/CLmax ile uyusmuyor.')
                if numpy_curve:
                    a_cos, a_sin = num(row, 'CL_VLM_cos_alpha'), num(row, 'CL_VLM_sin_alpha')
                    stall_rad = math.radians(expected_stall)
                    cl_stall = a_cos * math.cos(stall_rad) + a_sin * math.sin(stall_rad)
                    if not math.isclose(cl_stall, v['CL_max_3d_tahmini'], abs_tol=1e-5):
                        raise LLTError('LLT CSV: NumPy kesit stall acisi ve CLmax uyusmuyor.')
                    alpha_rad = math.radians(angle)
                    expected_cl = (v['CL_max_3d_tahmini'] if angle >= expected_stall else
                                   min(v['CL_max_3d_tahmini'], a_cos * math.cos(alpha_rad) + a_sin * math.sin(alpha_rad)))
                    if not math.isclose(cl, expected_cl, abs_tol=2e-6):
                        raise LLTError('LLT CSV: CL, NumPy VLM egri katsayilariyla uyusmuyor.')
                elif not birlesik and angle <= min(2.0, expected_stall) and angle >= -2.0:
                    expected_cl = min(v['CL_alpha_3d_per_deg'] * (angle - v['alpha_L0_deg']),
                                      v['CL_max_3d_tahmini'])
                    if not math.isclose(cl, expected_cl, abs_tol=2e-4):
                        raise LLTError('LLT CSV: CL egrisi dogrusal bolgede egim/alpha_L0 ile uyusmuyor.')
                if not birlesik and angle >= expected_stall and not math.isclose(cl, v['CL_max_3d_tahmini'], abs_tol=2e-4):
                    raise LLTError('LLT CSV: stall sonrasi CL, CLmax ile uyusmuyor.')
                if birlesik:
                    cl_ht, cdi_ht, cl_total, cdi_total = (num(row, k) for k in BIRLESIK_YUK_ALANLARI)
                    cdi_main = num(row, 'CDi_kanat')
                    oturma = num(row, 'HT_oturma_deg')
                    if not math.isclose(group.setdefault('HT_oturma_deg', oturma), oturma, abs_tol=1e-6):
                        raise LLTError('Ayni geometri icin celisen birlesik VLM kuyruk oturmasi.')
                    if (not math.isclose(cl + cl_ht, cl_total, abs_tol=2e-7)
                            or not math.isclose(cdi_main + cdi_ht, cdi_total, abs_tol=2e-8)):
                        raise LLTError('LLT CSV: VLM bilesen yukleri cozum toplamiyla uyusmuyor.')
                    yukler = (cdi_main, cl_ht, cdi_ht)
                    onceki = node['birlesik_yukler'].setdefault(angle, yukler)
                    if any(not same_value(x, y) for x, y in zip(onceki, yukler)):
                        raise LLTError('Ayni geometri/Re/alpha icin celisen birlesik VLM kuvveti.')
            if angle in node['curve'] and not math.isclose(cl,node['curve'][angle],rel_tol=1e-9,abs_tol=1e-10):
                raise LLTError('Ayni geometri/Re/alpha icin celisen CL.')
            node['curve'][angle]=cl
            if not vlm:
                cdi = num(row, 'CDi_inv') if row.get('CDi_inv') not in (None, '') else None
                if cdi is not None and cdi < 0.0:
                    raise LLTError('LLT CSV: CDi_inv negatif olamaz.')
                previous = node['cdi_inv_curve'].setdefault(angle, cdi)
                if not same_value(previous, cdi):
                    raise LLTError('Ayni geometri/Re/alpha icin celisen CDi_inv.')
        if not groups: raise LLTError('LLT CSV bos.')
        self.groups=list(groups.values()); self.by_profile={}
        for group in self.groups:
            group['vt_nodes']={}
            group['ht_nodes']={}
            for node in group['nodes'].values():
                if len(node['curve'])<2: raise LLTError('En az iki alpha noktasi gerekli.')
                if group['vlm'] and group['kapsam'] not in BIRLESIK_KUVVET_KAPSAMLARI:
                    stall = node['values']['alpha_stall_2d_deg']
                    points = sorted((a, c) for a, c in node['curve'].items() if a <= stall)
                    if any(c2 < c1 - 2e-5 for (_, c1), (_, c2) in zip(points, points[1:])):
                        raise LLTError('LLT CSV: VLM CL egrisi stall oncesi azaliyor.')
                cdi_curve = node['cdi_inv_curve']
                if cdi_curve and all(value is None for value in cdi_curve.values()):
                    cdi_curve.clear()
                if any(value is None for value in cdi_curve.values()):
                    raise LLTError('LLT CSV: geometri/Re dugumunde CDi_inv egrisi eksik.')
                if node['unavailable']:
                    self.errors.append({
                        'profil':profile(node['row']),
                        'geometri':{k:node['row'][k] for k in GEOMETRY},
                        'Re_aday':node['values']['Re_aday'],
                        'aciklama':node['unavailable'],
                    })
                v=node['values']
                if all(v[k] is not None for k in TAIL_COEFFICIENTS['HT']):
                    hr=v['Re_HT_kullanilan']
                    hvalues=tuple(v[k] for k in TAIL_COEFFICIENTS['HT'])
                    previous=group['ht_nodes'].setdefault(hr,hvalues)
                    if any(not same_value(x,y) for x,y in zip(previous,hvalues)):
                        raise LLTError('Ayni kullanilan HT Reynolds icin celisen katsayi.')
                if v['CL_alpha_VT_per_deg'] is None or v['e_VT'] is None:
                    continue
                r=v['Re_VT_kullanilan']
                pair=(v['CL_alpha_VT_per_deg'],v['e_VT'])
                old=group['vt_nodes'].setdefault(r,pair)
                if any(not math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-10) for x,y in zip(old,pair)):
                    raise LLTError('Ayni kullanilan VT Reynolds icin celisen katsayi.')
            self.by_profile.setdefault(profile(group['row']),[]).append(group)

    @classmethod
    def read(cls, path, flapped=False):
        with Path(path).open(encoding='utf-8-sig',newline='') as stream:
            first=stream.readline(); stream.seek(0)
            return cls(list(csv.DictReader(stream, delimiter=';' if first.count(';')>first.count(',') else ',')),path,flapped)

    def match(self, candidate):
        matches=[]
        geometry_id = text_field(candidate, 'vlm_geometri_id')
        base_id = text_field(candidate, 'temel_aday_id')
        configuration_id = text_field(candidate, 'konfigurasyon_id')
        extra = ek_geometri(candidate)
        for group in self.by_profile.get(profile(candidate),[]):
            row=group['row']
            if geometry_id and group['geometry_id'] != geometry_id:
                continue
            if not geometry_id and base_id and group['base_ids'] and base_id not in group['base_ids']:
                continue
            if any(not math.isclose(value, extra[alan], rel_tol=1e-7, abs_tol=6e-6)
                   for alan, value in group['extra'].items() if alan in extra):
                continue
            if not all(math.isclose(num(row,a),num(candidate,b),rel_tol=1e-5,abs_tol=6e-6) for a,b in GEOMETRY.items()):
                continue
            if self.flapped:
                width=float(candidate.get('b_flap_m') or min(1.,num(candidate,'b_w_m')))
                if not math.isclose(num(row,'b_flap_m'),width,rel_tol=1e-5,abs_tol=6e-6):
                    continue
                expected=str(candidate.get('flap_airfoil') or profile(candidate)+'_flap').lower()
                if str(row['flap_airfoil']).strip().lower()!=expected:
                    continue
            matches.append(group)
        if configuration_id:
            matches = [group for group in matches
                       if group['geometry_id'] and configuration_id in group['configuration_ids']] or matches
        if len(matches)!=1:
            raise LLTError(f'{self.source}: {profile(candidate)} icin ayni kanat/kuyruk/flap geometrisinde tek kayit bekleniyor; bulunan={len(matches)}')
        group=matches[0]
        for area,chord,ar in [('S_HT_m2','c_HT_m','AR_HT'),('S_VT_m2','c_VT_m','AR_VT')]:
            if not math.isclose(num(group['row'],area)/num(group['row'],chord)**2,num(candidate,ar),rel_tol=1e-4,abs_tol=6e-6):
                raise LLTError(f'LLT CSV: dikdortgen kuyruk {ar} uyusmuyor.')
        tail_profile=re.sub('[^a-z0-9]','',str(candidate.get('kuyruk_airfoil','')).lower())
        if tail_profile!='naca0010':
            raise LLTError('CSV kuyruk profilini belirtmiyor; mevcut uretici NACA0010. Farkli kuyruk kabul edilmedi.')
        return group

    def _wing_state(self, group, reynolds):
        nodes = group['nodes']
        allow_lower = self.flapped and math.isclose(min(nodes), 150000.0, abs_tol=1e-6)
        lo, hi, f, used = _bounds(nodes, reynolds, allow_lower=allow_lower)
        a, b = nodes[lo], nodes[hi]
        left = max(min(a['curve']), min(b['curve']))
        right = min(max(a['curve']), max(b['curve']))
        angles = sorted({x for x in a['curve'].keys() | b['curve'].keys() if left <= x <= right})
        if len(angles) < 2:
            raise LLTError('Re komsularinda ortak alpha araligi yok.')

        def curve_between(first, second):
            return {x: _at(first, x) + f * (_at(second, x) - _at(first, x)) for x in angles}

        kanat_alanlari = {'e': 'e_oswald', 'cl_max': 'CL_max_3d_tahmini', 'stall': 'alpha_stall_2d_deg',
                          'slope': 'CL_alpha_3d_per_deg', 'alpha_L0': 'alpha_L0_deg'}
        wing = {name: a['values'][col] + f * (b['values'][col] - a['values'][col]) for name, col in kanat_alanlari.items()}
        wing.update(curve=curve_between(a['curve'], b['curve']), Re_lo=lo, Re_hi=hi, Re_used=used)
        coupled_tail = None
        if group['kapsam'] in BIRLESIK_KUVVET_KAPSAMLARI:
            cdi_main, cl_ht, cdi_ht = (
                curve_between({x: row[i] for x, row in a['birlesik_yukler'].items()},
                              {x: row[i] for x, row in b['birlesik_yukler'].items()})
                for i in range(3)
            )
            wing.update(cdi_modeli=VLM_CDI_BIRLESIK, cdi_curve=cdi_main)
            coupled_tail = cl_ht, cdi_ht
        elif group['vlm']:
            wing['cdi_modeli'] = VLM_CDI_MODELI
        else:
            cdi_a, cdi_b = a['cdi_inv_curve'], b['cdi_inv_curve']
            if bool(cdi_a) != bool(cdi_b):
                raise LLTError('LLT CSV: komsu Reynolds dugumlerinin birinde CDi_inv egrisi eksik.')
            if cdi_a:
                wing['cdi_inv_curve'] = curve_between(cdi_a, cdi_b)
        return wing, (lo, hi, f, used), coupled_tail

    def wing_at_re(self, candidate, reynolds):
        """Drag tabloları ve performans fazları için aynı kanat eğrisi ve Re sınırları."""
        if not math.isfinite(reynolds) or reynolds <= 0.0:
            raise LLTError('Kanat Reynolds sayisi pozitif/sonlu olmali.')
        wing, _, _ = self._wing_state(self.match(candidate), reynolds)
        return wing

    def values_for(self, candidate, velocity, rho, mu, strict_re=False):
        if any(not math.isfinite(x) or x<=0 for x in (velocity,rho,mu)):
            raise LLTError('Hiz, yogunluk ve viskozite pozitif/sonlu olmali.')
        group=self.match(candidate)
        target={p:rho*velocity*num(candidate,c)/mu for p,c in [('w','c_root_w_m'),('HT','c_root_HT_m'),('VT','c_root_VT_m')]}
        wing, (lo, hi, f, used), coupled_tail = self._wing_state(group, target['w'])
        a,b=group['nodes'][lo],group['nodes'][hi]
        # Eksik düğümleri atlayıp daha uzak Re noktaları arasında interpolasyon yapma.
        for re_node in dict.fromkeys((lo, hi)):
            node = group['nodes'][re_node]
            if node['unavailable']:
                raise LLTError(
                    f'{self.source}: {profile(candidate)}, kanat Re={re_node:g}; '
                    f'kuyruk katsayilari kullanilamiyor: {node["unavailable"]}')
        v={k:a['values'][k]+f*(b['values'][k]-a['values'][k]) for k in a['values']}
        hl,hh,hf,hu=_bounds(group['ht_nodes'],target['HT'],allow_lower=True)
        ha,hb=group['ht_nodes'][hl],group['ht_nodes'][hh]
        for k,x,y in zip(TAIL_COEFFICIENTS['HT'],ha,hb):
            v[k]=x+hf*(y-x)
        v['Re_HT_kullanilan']=hu
        ht_lower=not math.isclose(hu,target['HT'],rel_tol=1e-9,abs_tol=1e-6)
        vl,vh,vf,vu=_bounds(group['vt_nodes'],target['VT'],allow_lower=True)
        va,vb=group['vt_nodes'][vl],group['vt_nodes'][vh]
        v['CL_alpha_VT_per_deg']=va[0]+vf*(vb[0]-va[0]);v['e_VT']=va[1]+vf*(vb[1]-va[1])
        v['Re_VT_kullanilan']=vu
        lower=not math.isclose(used,target['w'],rel_tol=1e-9,abs_tol=1e-6)
        vt_lower=not math.isclose(vu,target['VT'],rel_tol=1e-9,abs_tol=1e-6)
        if strict_re and (lower or ht_lower or vt_lower):
            raise LLTError('Alt sinir katsayisi gerekiyor; --llt-re-kontrol bu varsayimi reddeder.')
        refs={'w':used,'HT':hu,'VT':vu}
        meta={'llt_veri_kaynagi':self.source,'llt_katsayi_modu':'csv_alt_sinir_kabul' if (lower or ht_lower or vt_lower) else ('csv_re_interpolasyon' if lo!=hi else 'csv_tam_re'),
              'aero_kuvvet_kapsami':group['kapsam'],
              'llt_Re_uyumlu':not (lower or ht_lower or vt_lower),'llt_Re_interpolasyon':lo!=hi,
              'llt_sabit_Re_varsayimi':lower or ht_lower or vt_lower,'llt_kanat_alt_sinir_varsayimi':lower,
              'llt_VT_alt_sinir_varsayimi':vt_lower,'llt_HT_alt_sinir_varsayimi':ht_lower,
              'llt_Re_w_alt':lo,'llt_Re_w_ust':hi,'llt_Re_agirlik':f,
              'llt_Re_HT_alt':hl,'llt_Re_HT_ust':hh,
              'llt_Re_VT_alt':vl,'llt_Re_VT_ust':vh,
              'llt_model_notu':'; '.join(s for s in [
                 f'Kanat Re={target["w"]:.1f}, alt sinir {used:.1f} satiri kullanildi.' if lower else '',
                 f'HT Re={target["HT"]:.1f}, alt sinir {hu:.1f} katsayilari kullanildi.' if ht_lower else '',
                 f'VT Re={target["VT"]:.1f}, alt sinir {vu:.1f} katsayilari kullanildi.' if vt_lower else ''] if s)}
        for p in refs:
            meta['llt_Re_'+p+'_kaynak']=refs[p];meta['llt_Re_'+p+'_kullanilan']=refs[p];meta['llt_Re_'+p+'_ucus']=target[p]
        tail=dict(e=v['e_HT'],slope=v['CL_alpha_HT_per_deg'],cl_max=v['CL_max_HT'],stall=v['alpha_stall_HT_deg'],
                  alpha_min=-abs(v['alpha_stall_HT_deg']),alpha_max=v['alpha_stall_HT_deg'],
                  Re_lo=hl,Re_hi=hh)
        if coupled_tail is not None:
            cl_ht, cdi_ht = coupled_tail
            tail_area_ratio = num(candidate, 'S_HT_m2') / num(candidate, 'S_w_m2')
            tail.update(cl_curve={x: cl / tail_area_ratio for x, cl in cl_ht.items()},
                        cdi_ref_curve=cdi_ht, oturma_deg=group['HT_oturma_deg'], e=None)
            alpha_left, alpha_right = max(min(cl_ht), -2.0), min(max(cl_ht), 2.0)
            if alpha_left < alpha_right:
                tail['slope'] = (_at(tail['cl_curve'], alpha_right) - _at(tail['cl_curve'], alpha_left)) / (alpha_right - alpha_left)
        record={**a['row'],**v};record['Re_aday']=used
        record['HT_alt_sinir_varsayimi']=ht_lower
        record['Re_HT_durumu']=('alt_sinir_sabit_katsayi' if ht_lower else
                                'tam_eslesme' if hl==hh else f'ara deger {hl:g}-{hh:g}')
        return wing,tail,meta,record


def _bounds(values, target, allow_lower=False):
    xs=sorted(values)
    for x in xs:
        if math.isclose(x,target,rel_tol=1e-9,abs_tol=1e-7): return x,x,0.0,x
    if target<xs[0] and allow_lower: return xs[0],xs[0],0.0,xs[0]
    if target<xs[0] or target>xs[-1]:
        raise LLTError(f'Re/alpha hedefi {target:.6g}, veri araligi disinda [{xs[0]:.6g}, {xs[-1]:.6g}].')
    for lo,hi in zip(xs,xs[1:]):
        if lo<target<hi: return lo,hi,(target-lo)/(hi-lo),target
    raise LLTError('Re/alpha araligi bulunamadi.')


def _at(curve, alpha):
    lo,hi,f,_=_bounds(curve,alpha)
    return curve[lo]+f*(curve[hi]-curve[lo])


def cl_at_alpha(curve, alpha):
    """Tüm fazlar için aynı LLT CL eğrisinde doğrusal ara değerleme."""
    return _at(curve, alpha)
