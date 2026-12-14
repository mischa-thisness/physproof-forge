# Gate `G6` Primary arXiv TeX Parameter & Zero-Point Extraction Dossier

> **Gate:** `G6` (Primary-Source Cosmology Table & Zero-Point Verification for Wave 1 `B4` & Wave 3 `C4`)  
> **Governing Charter:** Executive Council Decision Record `CNL-20261214-15F6` (`APPROVE_WITH_GATES`, 7/7) & Deep Research Dossier `DR-20261214-CE6C`  
> **Extraction Protocol:** Read-only primary arXiv e-print source tarballs (`*.tex` & embedded vector table PDF) fetched directly from `https://arxiv.org/e-print/<id>` into ephemeral scratch storage (not committed). Zero raw survey catalogs bundled (`G0-SPDX` compliant).

---

## Executive Summary & Critical Primary-Source Catches

All five primary arXiv sources mandated by Gate `G6` were extracted verbatim from their arXiv e-print archives with exact file and line anchors. Three findings directly impact Wave 1 `B4` (`PhysProof` rational/interval bridges) and Wave 3 `C4` (Colab GPU JAX/FP64 BAO+CMB+SNe campaign):

1. **CCHP JWST `arXiv:2408.06153` Revision Catch (v1 vs. accepted `Ho2024.tex`):** Secondary summaries often cite earlier v1 values (`69.85` / `67.96` / `72.05`), whereas the current primary arXiv `2408.06153` source (`Ho2024.tex`) reports the accepted TRGB + JAGB analysis calibrated via NGC 4258 (`1.5%` geometric maser anchor) tied to CSP $B$-band SNe Ia:
   - Adopted `HST+JWST` TRGB (24 SNe): $H_0 = 70.39 \pm 1.22\,(\text{stat}) \pm 1.33\,(\text{sys}) \pm 0.70\,(\sigma_{\text{SN}})\ \text{km s}^{-1}\text{Mpc}^{-1}$ (quadrature total $\pm 1.94$, cited in ACT DR6 `main.tex:1090` as $70.4 \pm 1.9$).
   - `JWST`-only TRGB (11 SNe): $H_0 = 68.81 \pm 1.79\,(\text{stat}) \pm 1.32\,(\text{sys})$.
   - `JWST`-only JAGB (8 SNe): $H_0 = 67.80 \pm 2.17\,(\text{stat, }\times 1.45) \pm 1.64\,(\text{sys})$.
2. **DESI DR2 `arXiv:2503.14738` 13-Point Vector Ordering Guard:** Table `tab:alphas` (`main.tex:566-591`) lists all 7 cosmological BAO tracers (`BGS`, `LRG1`, `LRG2`, `LRG3+ELG1`, `ELG2`, `QSO`, `Lya`) with $D_M/r_d$ before $D_H/r_d$, whereas the public `spdx=null` runtime data file (`desi_gaussian_bao_ALL_GCcomb_mean.txt`, `/tmp`-only at Colab runtime) lists `Lya` ($z_{\text{eff}} = 2.330$) as `(DH_over_rs, DM_over_rs)`. Any `C4` likelihood loader **must** map rows by explicit `(z_eff, quantity)` keys rather than positional offsets.
3. **Efstathiou `arXiv:2408.07175` Low-$z$ vs. High-$z$ Photometric Offset (`SNpaper.tex:353, 391, 501-531`):** Common SNe between Pantheon+ and DES5Y exhibit $\langle m_{\text{Pan}} - m_{\text{DES}}\rangle = -0.0122 \pm 0.0006\ \text{mag}$ printed in `tab:magfits` at high redshift (`DES5Y`, $N=145$, $z_{\text{med}}=0.329$) versus $-0.0482 \pm 0.0057\ \text{mag}$ across all low-$z$ common SNe ($N=187$, $z_{\text{med}}=0.038$; Foundation printed $-0.0508 \pm 0.0007\ \text{mag}$, $N=118$), giving a mean differential shift of $-0.0360\ \text{mag}$ (DES V25 inventory: $\Delta\mu_{\text{offset}} = -0.042\ \text{mag}$). **Upstream Paper Typo Guard (`G6` Audit Catch):** `tab:magfits` (`L521-522`) has a $10\times$ decimal typo on `DES5Y` (`0.0006`) and `FOUND` (`0.0007`), whereas the paper's prose (`L353`, `L391`) states `DES5Y` dispersion $0.067\ \text{mag}$ ($\text{SE} \approx 0.067/\sqrt{145} \approx 0.0056\ \text{mag}$) and `FOUND` $= -0.051 \pm 0.007\ \text{mag}$. Therefore, `B4` and `C4` must use the conservative quadrature error $-0.0360 \pm 0.0080\ \text{mag}$ ($\sqrt{0.0057^2 + 0.0056^2}$) or the nominal $\pm 0.04\ \text{mag}$ zero-point nuisance — never the table-typo $\pm 0.0009\ \text{mag}$. Subtracting $0.04\ \text{mag}$ from DES5Y $z<0.1$ SNe collapses DES5Y's $w_0 w_a$CDM preference from $\Delta\chi^2 = 12.5$ (vs. Planck $\Lambda$CDM) / $7.4$ (vs. DES5Y $\Lambda$CDM) down to $\Delta\chi^2 = 2.5$ (`SNpaper.tex:279-290, 414-421`). Therefore, `C4` must report DES5Y with and without the $\pm 0.04\ \text{mag}$ low-$z$ zero-point nuisance marginalization alongside Pantheon+ and Union3.

---

## 1. ACT DR6 Power Spectra, Likelihoods & $\Lambda$CDM (`arXiv:2503.14452`)

- **Primary Source Files:**
  - `tables/TABLE_LCDM_MAIN_COSMO_250515.pdf` (embedded vector Table 5 / `tab:lcdm_params`, referenced at `main.tex:968-976`)
  - `tables/LCDM_TT_TE_EE.tex` (Table `tab:TTTEEE_PACT`, referenced at `main.tex:1056-1061`)
  - `main.tex:143-146, 1005-1017, 1047-1049, 1075-1118`

### 1.1 Main $\Lambda$CDM Sampled & Derived Constraints (`TABLE_LCDM_MAIN_COSMO_250515.pdf`)

All 6 columns use Planck Sroll2 large-scale $EE$ data for $\tau$. `P-ACT` combines ACT DR6 with Planck PR3 ($\ell < 1000$ in $T$, $\ell < 600$ in $P$); `P-ACT-LB` adds ACT+Planck CMB lensing and DESI DR1 BAO; `P-ACT-LB2` substitutes DESI DR2 BAO.

| Parameter | ACT | Planck (PR3+Sroll2) | W-ACT | P-ACT | P-ACT-LB (DR1) | P-ACT-LB2 (DR2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **$10^4\theta_{\text{MC}}$** | $104.056 \pm 0.031$ | $104.088 \pm 0.031$ | $104.066 \pm 0.029$ | $104.073 \pm 0.025$ | $104.086 \pm 0.025$ | $104.090 \pm 0.024$ |
| **$10^2\Omega_b h^2$** | $2.259 \pm 0.017$ | $2.237 \pm 0.015$ | $2.263 \pm 0.012$ | $2.250 \pm 0.011$ | $2.256 \pm 0.011$ | $2.258 \pm 0.010$ |
| **$10^2\Omega_c h^2$** | $12.38 \pm 0.21$ | $12.00 \pm 0.14$ | $12.20 \pm 0.18$ | $11.93 \pm 0.12$ | $11.79 \pm 0.09$ | $11.74 \pm 0.06$ |
| **$\log(10^{10} A_s)$** | $3.053 \pm 0.013$ | $3.054^{+0.012}_{-0.013}$ | $3.057^{+0.010}_{-0.012}$ | $3.056 \pm 0.013$ | $3.060^{+0.011}_{-0.012}$ | $3.062^{+0.010}_{-0.012}$ |
| **$n_s$** | $0.9666 \pm 0.0077$ | $0.9651 \pm 0.0044$ | $0.9660 \pm 0.0046$ | $0.9709 \pm 0.0038$ | $0.9743 \pm 0.0034$ | $0.9752 \pm 0.0030$ |
| **$\tau$ [%]** | $5.62^{+0.53}_{-0.63}$ | $5.90^{+0.55}_{-0.65}$ | $5.71^{+0.54}_{-0.64}$ | $6.03^{+0.55}_{-0.65}$ | $6.32^{+0.55}_{-0.66}$ | $6.43^{+0.55}_{-0.67}$ |
| **$H_0$ [km/s/Mpc]** | $66.11 \pm 0.79$ | $67.31 \pm 0.61$ | $66.78 \pm 0.68$ | $67.62 \pm 0.50$ | $68.22 \pm 0.36$ | $68.43 \pm 0.27$ |
| **$\Omega_m$ [%]** | $33.7 \pm 1.3$ | $31.58 \pm 0.85$ | $32.6 \pm 1.1$ | $31.16 \pm 0.71$ | $30.32 \pm 0.48$ | $30.03 \pm 0.35$ |
| **$\Omega_b$ [%]** | $5.17 \pm 0.12$ | $4.937 \pm 0.070$ | $5.075 \pm 0.098$ | $4.920 \pm 0.063$ | $4.847 \pm 0.044$ | $4.821 \pm 0.033$ |
| **$\Omega_c$ [%]** | $28.3 \pm 1.2$ | $26.50 \pm 0.78$ | $27.37 \pm 0.96$ | $26.10 \pm 0.65$ | $25.34 \pm 0.44$ | $25.07 \pm 0.32$ |
| **$\Omega_\Lambda$ [%]** | $66.3 \pm 1.3$ | $68.41 \pm 0.85$ | $67.4 \pm 1.1$ | $68.83 \pm 0.71$ | $69.67 \pm 0.48$ | $69.97 \pm 0.35$ |
| **$10^2\Omega_m h^2$** | $14.70 \pm 0.21$ | $14.31 \pm 0.13$ | $14.53 \pm 0.18$ | $14.25 \pm 0.12$ | $14.11 \pm 0.08$ | $14.061 \pm 0.063$ |
| **$\sigma_8$** | $0.8263 \pm 0.0074$ | $0.8151 \pm 0.0066$ | $0.8221 \pm 0.0070$ | $0.8149 \pm 0.0063$ | $0.8126 \pm 0.0046$ | $0.8119^{+0.0042}_{-0.0049}$ |
| **$S_8$** | $0.875 \pm 0.023$ | $0.836 \pm 0.016$ | $0.857 \pm 0.020$ | $0.830 \pm 0.014$ | $0.8169 \pm 0.0087$ | $0.8122 \pm 0.0071$ |
| **Age [Gyr]** | $13.801 \pm 0.023$ | $13.800 \pm 0.024$ | $13.788 \pm 0.019$ | $13.789 \pm 0.018$ | $13.772 \pm 0.015$ | $13.767 \pm 0.014$ |
| **$10^4\theta_\star$** | $104.075 \pm 0.031$ | $104.109 \pm 0.031$ | $104.085 \pm 0.029$ | $104.094 \pm 0.025$ | $104.107 \pm 0.025$ | $104.111 \pm 0.024$ |
| **$r_{s,\star}$ [Mpc]** | $143.32 \pm 0.54$ | $144.43 \pm 0.31$ | $143.74 \pm 0.45$ | $144.53 \pm 0.29$ | $144.85 \pm 0.22$ | $144.96 \pm 0.17$ |
| **$r_d$ [Mpc]** | $145.88 \pm 0.56$ | $147.09 \pm 0.30$ | $146.30 \pm 0.46$ | $147.14 \pm 0.29$ | $147.45 \pm 0.23$ | $147.57 \pm 0.19$ |
| **$-2\ln\mathcal{L}^{\text{MAP}}_{\text{post}}$** | $1929.71$ | $996.82$ | $3934.93$ | $2180.49$ | $2216.71$ | $2214.72$ |
| **$\chi^2_{\text{MFLike}}$ ($N=1651$)** | $1590.91$ | — | $1592.20$ | $1597.72$ | $1598.13$ | $1599.93$ |
| **$\chi^2_{\text{DESI-BAO}}$** | — | — | — | — | $15.48\ (12)$ | $11.77\ (13)$ |

### 1.2 P-ACT Spectrum Split: TT vs. TE vs. EE (`tables/LCDM_TT_TE_EE.tex:1-16`)

| Parameter | P-ACT TT | P-ACT TE | P-ACT EE |
| :--- | :---: | :---: | :---: |
| $10^4\theta_{\text{MC}}$ | $104.089 \pm 0.051$ | $104.094 \pm 0.038$ | $104.036 \pm 0.044$ |
| $10^2\Omega_b h^2$ | $2.260 \pm 0.018$ | $2.219 \pm 0.020$ | $2.314 \pm 0.043$ |
| $10^2\Omega_c h^2$ | $11.73 \pm 0.21$ | $12.08 \pm 0.20$ | $12.06 \pm 0.26$ |
| $10^2 n_s$ | $97.30 \pm 0.55$ | $97.4 \pm 1.4$ | $97.6 \pm 1.2$ |
| $H_0$ [km/s/Mpc] | $68.47 \pm 0.91$ | $66.92 \pm 0.76$ | $67.6 \pm 1.2$ |
| $10^2\Omega_m$ | $30.0 \pm 1.2$ | $32.1 \pm 1.2$ | $31.6 \pm 1.6$ |
| $10^2\sigma_8$ | $80.37 \pm 0.92$ | $82.3 \pm 1.5$ | $82.5 \pm 1.5$ |

*(Note: `main.tex:1103` states that P-ACT EE polarization alone independently rules out a $\Lambda$CDM model with $H_0 = 73\ \text{km/s/Mpc}$ at $>4\sigma$.)*

---

## 2. DESI DR2 Results II: BAO & Cosmological Constraints (`arXiv:2503.14738`)

- **Primary Source File:** `main.tex` (`tab:alphas` L566–591, `tab:cosmo_constraints` L736–793, `tab:dchisq` L896–922, `tab:neutrino_constraints` L1010–1037, pivot text L926).

### 2.1 DESI DR2 BAO Distance Measurements (`main.tex:566-591`, `tab:alphas`)

The top 7 rows (`BGS` through `Lya`) constitute the 13-element cosmological inference data vector (`BGS`: 1 isotropic datum; `LRG1`–`Lya`: 6 anisotropic `(D_M/r_d, D_H/r_d)` pairs with correlations $r_{M,H}$). The bottom two rows (`LRG3`, `ELG1`) are superseded by `LRG3+ELG1` and not used in cosmology fits.

| Tracer | $z_{\text{eff}}$ | $\alpha_{\text{iso}}$ | $\alpha_{\text{AP}}$ | $D_V/r_d$ | $D_M/D_H$ | $r_{V,M/H}$ | $D_M/r_d$ | $D_H/r_d$ | $r_{M,H}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BGS`** | `0.295` | $0.9857 \pm 0.0093$ | — | $7.942 \pm 0.075$ | — | — | — | — | — |
| **`LRG1`** | `0.510` | $0.9911 \pm 0.0077$ | $0.9555 \pm 0.0261$ | $12.720 \pm 0.099$ | $0.622 \pm 0.017$ | `0.050` | $13.588 \pm 0.167$ | $21.863 \pm 0.425$ | `-0.459` |
| **`LRG2`** | `0.706` | $0.9749 \pm 0.0067$ | $0.9842 \pm 0.0227$ | $16.050 \pm 0.110$ | $0.892 \pm 0.021$ | `-0.018` | $17.351 \pm 0.177$ | $19.455 \pm 0.330$ | `-0.404` |
| **`LRG3+ELG1`** | `0.934` | $0.9886 \pm 0.0046$ | $1.0237 \pm 0.0157$ | $19.721 \pm 0.091$ | $1.223 \pm 0.019$ | `0.056` | $21.576 \pm 0.152$ | $17.641 \pm 0.193$ | `-0.416` |
| **`ELG2`** | `1.321` | $0.9911 \pm 0.0071$ | $1.0257 \pm 0.0237$ | $24.252 \pm 0.174$ | $1.948 \pm 0.045$ | `0.202` | $27.601 \pm 0.318$ | $14.176 \pm 0.221$ | `-0.434` |
| **`QSO`** | `1.484` | $1.0032 \pm 0.0153$ | $0.9885 \pm 0.0564$ | $26.055 \pm 0.398$ | $2.386 \pm 0.136$ | `0.044` | $30.512 \pm 0.760$ | $12.817 \pm 0.516$ | `-0.500` |
| **`Lya`** | `2.330` | $0.9971 \pm 0.0082$ | $1.0071 \pm 0.0216$ | $31.267 \pm 0.256$ | $4.518 \pm 0.097$ | `0.574` | $38.988 \pm 0.531$ | $8.632 \pm 0.101$ | `-0.431` |
| *`LRG3` (unused)* | `0.922` | $0.9936 \pm 0.0053$ | $0.9996 \pm 0.0172$ | $19.656 \pm 0.105$ | $1.232 \pm 0.021$ | `0.106` | $21.648 \pm 0.178$ | $17.577 \pm 0.213$ | `-0.406` |
| *`ELG1` (unused)* | `0.955` | $0.9888 \pm 0.0091$ | $1.0574 \pm 0.0291$ | $20.008 \pm 0.183$ | $1.220 \pm 0.033$ | `0.420` | $21.707 \pm 0.335$ | $17.803 \pm 0.297$ | `-0.462` |

### 2.2 Cosmological Parameter Constraints (`main.tex:736-793`, `tab:cosmo_constraints`)

| Model / Dataset | $\Omega_m$ | $H_0$ [km/s/Mpc] | $10^3\Omega_K$ | $w$ or $w_0$ | $w_a$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$\Lambda$CDM — CMB** | $0.3169 \pm 0.0065$ | $67.14 \pm 0.47$ | — | — | — |
| **$\Lambda$CDM — DESI** | $0.2975 \pm 0.0086$ | — | — | — | — |
| **$\Lambda$CDM — DESI+BBN** | $0.2977 \pm 0.0086$ | $68.51 \pm 0.58$ | — | — | — |
| **$\Lambda$CDM — DESI+BBN+$\theta_*$** | $0.2967 \pm 0.0045$ | $68.45 \pm 0.47$ | — | — | — |
| **$\Lambda$CDM — DESI+CMB** | $0.3027 \pm 0.0036$ | $68.17 \pm 0.28$ | — | — | — |
| **$\Lambda$CDM+$\Omega_K$ — DESI+CMB** | $0.3034 \pm 0.0037$ | $68.50 \pm 0.33$ | $2.3 \pm 1.1$ | — | — |
| **$w$CDM — DESI+CMB** | $0.2927 \pm 0.0073$ | $69.51 \pm 0.92$ | — | $-1.055 \pm 0.036$ | — |
| **$w$CDM — DESI+CMB+Pantheon+** | $0.3047 \pm 0.0051$ | $67.97 \pm 0.57$ | — | $-0.995 \pm 0.023$ | — |
| **$w$CDM — DESI+CMB+Union3** | $0.3044 \pm 0.0059$ | $68.01 \pm 0.68$ | — | $-0.997 \pm 0.027$ | — |
| **$w$CDM — DESI+CMB+DESY5** | $0.3098 \pm 0.0050$ | $67.34 \pm 0.54$ | — | $-0.971 \pm 0.021$ | — |
| **$w_0 w_a$CDM — DESI** | $0.352^{+0.041}_{-0.018}$ | — | — | $-0.48^{+0.35}_{-0.17}$ | $<-1.34$ |
| **$w_0 w_a$CDM — DESI+Pantheon+** | $0.298^{+0.025}_{-0.011}$ | — | — | $-0.888^{+0.055}_{-0.064}$ | $-0.17 \pm 0.46$ |
| **$w_0 w_a$CDM — DESI+Union3** | $0.328^{+0.019}_{-0.014}$ | — | — | $-0.70 \pm 0.11$ | $-0.99 \pm 0.57$ |
| **$w_0 w_a$CDM — DESI+DESY5** | $0.319^{+0.017}_{-0.011}$ | — | — | $-0.781^{+0.067}_{-0.076}$ | $-0.72 \pm 0.47$ |
| **$w_0 w_a$CDM — DESI+$(\theta_*,\omega_b,\omega_{bc})_{\text{CMB}}$** | $0.353 \pm 0.022$ | $63.7^{+1.7}_{-2.2}$ | — | $-0.43 \pm 0.22$ | $-1.72 \pm 0.64$ |
| **$w_0 w_a$CDM — DESI+CMB (no lensing)** | $0.352 \pm 0.021$ | $63.7^{+1.7}_{-2.1}$ | — | $-0.43 \pm 0.21$ | $-1.70 \pm 0.60$ |
| **$w_0 w_a$CDM — DESI+CMB** | $0.353 \pm 0.021$ | $63.6^{+1.6}_{-2.1}$ | — | $-0.42 \pm 0.21$ | $-1.75 \pm 0.58$ |
| **$w_0 w_a$CDM — DESI+CMB+Pantheon+** | $0.3114 \pm 0.0057$ | $67.51 \pm 0.59$ | — | $-0.838 \pm 0.055$ | $-0.62^{+0.22}_{-0.19}$ |
| **$w_0 w_a$CDM — DESI+CMB+Union3** | $0.3275 \pm 0.0086$ | $65.91 \pm 0.84$ | — | $-0.667 \pm 0.088$ | $-1.09^{+0.31}_{-0.27}$ |
| **$w_0 w_a$CDM — DESI+CMB+DESY5** | $0.3191 \pm 0.0056$ | $66.74 \pm 0.56$ | — | $-0.752 \pm 0.057$ | $-0.86^{+0.23}_{-0.20}$ |

### 2.3 $w_0 w_a$CDM vs. $\Lambda$CDM $\Delta\chi^2_{\text{MAP}}$, Frequentist Significance & $\Delta\text{DIC}$ (`main.tex:896-926`, `tab:dchisq`)

| Dataset Combination | $\Delta\chi^2_{\text{MAP}}$ | Significance (2 dof) | $\Delta(\text{DIC})$ |
| :--- | :---: | :---: | :---: |
| DESI | $-4.7$ | $1.7\sigma$ | $-0.8$ |
| DESI+$(\theta_*,\omega_b,\omega_{bc})_{\text{CMB}}$ | $-8.0$ | $2.4\sigma$ | $-4.4$ |
| DESI+CMB (no lensing) | $-9.7$ | $2.7\sigma$ | $-5.9$ |
| DESI+CMB | $-12.5$ | $3.1\sigma$ | $-8.7$ |
| DESI+Pantheon+ | $-4.9$ | $1.7\sigma$ | $-0.7$ |
| DESI+Union3 | $-10.1$ | $2.7\sigma$ | $-6.0$ |
| DESI+DESY5 | $-13.6$ | $3.3\sigma$ | $-9.3$ |
| DESI+DESY3 ($3\times 2$pt) | $-7.3$ | $2.2\sigma$ | $-2.8$ |
| DESI+DESY3 ($3\times 2$pt)+DESY5 | $-13.8$ | $3.3\sigma$ | $-9.1$ |
| **DESI+CMB+Pantheon+** | **$-10.7$** | **$2.8\sigma$** | **$-6.8$** |
| **DESI+CMB+Union3** | **$-17.4$** | **$3.8\sigma$** | **$-13.5$** |
| **DESI+CMB+DESY5** | **$-21.0$** | **$4.2\sigma$** | **$-17.2$** |

- **Pivot Redshifts (`main.tex:926`):** DESI+CMB: $z_p = 0.53$, $w_p = -1.024 \pm 0.043$; DESI+CMB+DESY5: $z_p = 0.31$, $w_p = -0.954 \pm 0.024$.
- **Neutrino Mass Upper Limits (95% CL, $\sum m_\nu > 0$ prior, `tab:neutrino_constraints` `main.tex:1010-1037`):**
  - $\Lambda$CDM+$\sum m_\nu$: `< 0.0642 eV` (`CamSpec`), `< 0.0774 eV` (`LoLLiPoP-HiLLiPoP`), `< 0.0691 eV` (`Plik`).
  - $w_0 w_a$CDM+$\sum m_\nu$: `< 0.163 eV` (DESI+CMB), `< 0.117 eV` (+Pantheon+), `< 0.139 eV` (+Union3), `< 0.129 eV` (+DESY5).

---

## 3. CCHP JWST Hubble Constant (`arXiv:2408.06153`)

- **Primary Source File:** `Ho2024.tex` (Abstract L95–102, Table `tab:mcmc` L647–669, Table `tab:hovalues` L681–726, Table `tab:hoerrors` L997–1010).
- **Zero-Point Anchor:** Geometric megamaser distance to NGC 4258 (Reid et al. 2019, `1.5%` distance uncertainty); tied to Carnegie Supernova Project (CSP) $B$-band SNe Ia ($z > 0.01$, $287$–$291$ distant SNe).

### 3.1 Summary of Primary $H_0$ Determinations (`Ho2024.tex:98, 647-726, 994-1010`)

| Method / Sample | Calibrators ($N_{\text{SN}}$) | $H_0$ [km/s/Mpc] | Stat / Sys / $\sigma_{\text{SN}}$ Breakdown | Source Anchor |
| :--- | :---: | :---: | :--- | :--- |
| **Adopted: TRGB (`HST+JWST`, CSP $B$)** | **24** | **$70.39$** | $\pm 1.22\,(\text{stat}) \pm 1.33\,(\text{sys}) \pm 0.70\,(\sigma_{\text{SN}})$ (`1.7%` / `1.9%` / `1.0%`) | `Ho2024.tex:98, 720, 994, 1005` |
| **TRGB (`JWST` only, CSP $B$)** | 11 | $68.81$ | $\pm 1.79\,(\text{stat}) \pm 1.32\,(\text{sys})$ (MCMC table: $\pm 1.80$ / $+1.80,-1.77$; `2.6%` / `1.9%` / `1.0%`) | `Ho2024.tex:98, 666, 700, 1001` |
| **JAGB (`JWST` only, CSP $B$)** | 8 *(excl. 3)* | $67.80$ | $\pm 2.17\,(\text{stat, }\times 1.45) \pm 1.64\,(\text{sys})$ (raw `pymc` stat $+1.50,-1.48$; `3.0%` / `2.4%` / `1.0%`) | `Ho2024.tex:98, 666, 706, 1002` |
| JAGB (`JWST`, all 11 SNe, CSP $B$) | 11 | $68.75$ | $+1.56,-1.52$ (raw `pymc` stat) | `Ho2024.tex:705` |
| Averaged (TRGB, JAGB) (`JWST`, CSP $B$) | 11 | $69.02$ | $\pm 1.56$ (`tab:mcmc`) / $+1.69,-1.63$ (`tab:hovalues`; `2.4%` / `1.8%` / `1.0%`) | `Ho2024.tex:666, 710, 1003` |
| Averaged (TRGB, JAGB) (`JWST`, CSP $B$) | 8 | $67.60$ | $+1.58,-1.51$ (`pymc` stat) | `Ho2024.tex:711` |
| TRGB + Pantheon+ $B$ (R22 NGC 4258 cov.) | 11 | $69.29$ | Cross-check applying CCHP ZP to R22 covariance matrix | `Ho2024.tex:715, 725` |
| JAGB + Pantheon+ $B$ (R22 NGC 4258 cov.) | 8 | $68.80$ | Cross-check applying CCHP ZP to R22 covariance matrix | `Ho2024.tex:716, 725` |
| *SH0ES R22 Cepheids (NGC 4258 anchor only, quoted in note d)* | — | $72.51 \pm 1.54$ | Combined stat+sys (R22 NGC 4258 anchor reference) | `Ho2024.tex:725` |

### 3.2 MCMC Calibration Parameters (`Ho2024.tex:658-666`, `tab:mcmc`)

| Parameter | $\text{TRGB}_{\text{tot}}$ (24) | $\text{TRGB}_{\text{JWST}}$ (11) | $\text{JAGB}_{\text{JWST}}$ (8) | TRGB+JAGB (11) |
| :--- | :---: | :---: | :---: | :---: |
| $P^0$ (mag) | $-19.18 \pm 0.04$ | $-19.23 \pm 0.05$ | $-19.26 \pm 0.05$ | $-19.22 \pm 0.05$ |
| $\sigma_{\text{cal}}$ (mag) | $0.15 \pm 0.03$ | $0.16 \pm 0.05$ | $0.11 \pm 0.05$ | $0.15 \pm 0.05$ |
| $\sigma_{\text{int}}$ (mag) | $0.19 \pm 0.01$ | $0.19 \pm 0.01$ | $0.19 \pm 0.01$ | $0.19 \pm 0.01$ |

---

## 4. KiDS-Legacy Cosmic Shear (`arXiv:2503.19441`)

- **Primary Source File:** `KiDSLegacy_CosmicShear.tex` (Abstract L282–300, Table `tab:S8constraints` L1508–1535, Table `tab:S8constraints_xipm` L2440–2452, Baryon feedback L1886–1897).
- **Survey Footprint & Depth:** $1347\ \text{deg}^2$ nine-band optical+NIR imaging, $z_B \le 2.0$.
- **Planck Agreement Headline (`L284, L1939`):** Fiducial COSEBIs $E_n$ $S_8 \equiv \sigma_8\sqrt{\Omega_m/0.3} = 0.815^{+0.016}_{-0.021}$ agrees with Planck Legacy CMB at **$0.73\sigma$**.

### 4.1 Fiducial $S_8$ ($\alpha = 0.50$) and Optimal $\Sigma_8 = \sigma_8(\Omega_m/0.3)^\alpha$ Constraints

| Parameter | Statistic | $\alpha$ | $\chi^2$ / dof (PTE) | Marginal Mode + HPDI (Fiducial) | MAP + PJ-HPD | Marginal Mean + CI | Source Anchor |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **$S_8$** | **COSEBIs $E_n$** | `0.50` | `127.8 / 120.5` (`0.307`) | **$0.815^{+0.016}_{-0.021}$** | $0.811^{+0.022}_{-0.015}$ | $0.813 \pm 0.018$ | `L1517` |
| $S_8$ | Band Powers $C_E$ | `0.50` | `151.0 / 162.5` (`0.731`) | $0.799^{+0.022}_{-0.025}$ | $0.804^{+0.016}_{-0.031}$ | $0.797^{+0.023}_{-0.024}$ | `L1518` |
| $S_8$ | 2PCF $\xi_\pm$ | `0.50` | `413.1 / 351.5` (`0.013`) | $0.825^{+0.017}_{-0.018}$ | $0.827^{+0.022}_{-0.015}$ | $0.825^{+0.018}_{-0.017}$ | `L2448` |
| **$\Sigma_8$** | **COSEBIs $E_n$** | `0.58` | `127.8 / 120.5` (`0.307`) | **$0.821^{+0.014}_{-0.016}$** | $0.817^{+0.029}_{-0.006}$ | $0.820 \pm 0.015$ | `L1520` |
| $\Sigma_8$ | Band Powers $C_E$ | `0.60` | `151.0 / 162.5` (`0.731`) | $0.813^{+0.018}_{-0.016}$ | $0.822^{+0.017}_{-0.020}$ | $0.813 \pm 0.017$ | `L1521` |
| $\Sigma_8$ | 2PCF $\xi_\pm$ | `0.55` | `413.1 / 351.5` (`0.013`) | $0.821 \pm 0.016$ | $0.825^{+0.025}_{-0.013}$ | $0.821 \pm 0.016$ | `L2449` |

- **Baryon Feedback Constraint (Planck Cosmology Prior, `L1894`):** $\log_{10}(T_{\text{AGN}}/\text{K}) \le 7.71\ (68\%)$ and $\le 8.01\ (95\%)$ one-sided upper limit; contribution to $P(k)$ negligible for $k \lesssim 0.2\,h/\text{Mpc}$.

---

## 5. Efstathiou SNe Ia Photometric Systematics (`arXiv:2408.07175`)

- **Primary Source File:** `SNpaper.tex` (Abstract L80–102, Unshifted fits L259–290, Recalibrated $-0.04\ \text{mag}$ fit L414–426, DES V25 inventory L469–489, Table `tab:magfits` L501–531, Conclusions L552–595).

### 5.1 Common-Supernova Magnitude Offsets (`SNpaper.tex:501-531`, `tab:magfits`)

| Subsample | Common $N$ | $z_{\text{median}}$ | $\langle m_{\text{Pan}} - m_{\text{DES}}\rangle$ [mag] |
| :--- | :---: | :---: | :---: |
| **`DES5Y` (high-$z$)** | **145** | `0.329` | **$-0.0122 \pm 0.0006$** |
| **`FOUND` (low-$z$)** | **118** | `0.043` | **$-0.0508 \pm 0.0007$** |
| `CFA3S` | 14 | `0.037` | $-0.0344 \pm 0.0111$ |
| `CFA3K` | 27 | `0.033` | $-0.0616 \pm 0.0163$ |
| `CFA4P2` | 18 | `0.038` | $-0.0547 \pm 0.0196$ |
| `CFA4P3` | 3 | `0.033` | `(+0.029)` *(mean only)* |
| `CSP` | 7 | `0.038` | $+0.0036 \pm 0.0207$ |
| **`All low z` combined** | **187** | `0.038` | **$-0.0482 \pm 0.0057$** |

### 5.2 Derived Differential Offset & Cosmological Impact (`SNpaper.tex:259-290, 414-426, 469-479`)

- **Low-$z$ minus High-$z$ Shift & Upstream `tab:magfits` $10\times$ Typo Guard (`SNpaper.tex:353, 391, 521-522`):**
  - **Upstream Paper Caution:** `tab:magfits` (`L521-522`) prints `DES5Y` as `± 0.0006` and `FOUND` as `± 0.0007` (a $10\times$ decimal typo in the paper's table), contradicting the paper's own prose: `L353` gives `DES5Y` dispersion `0.067 mag` ($N = 145 \Rightarrow \text{SE} \approx 0.0056\ \text{mag}$), and `L391` gives `FOUND` $= -0.051 \pm 0.007\ \text{mag}$.
  - **Conservative `All low z` minus `DES5Y` (recommended for `B4` & `C4`):** $(-0.0482) - (-0.0122) = -0.0360 \pm 0.0080\ \text{mag}$ (quadrature $\sqrt{0.0057^2 + 0.0056^2}$).
  - **Conservative `FOUND` minus `DES5Y`:** $(-0.0508) - (-0.0122) = -0.0386 \pm 0.0090\ \text{mag}$ (using prose `± 0.007` and `± 0.0056`; **do not** use the `± 0.0009 mag` artifact of the table typo).
  - DES V25 decomposition quoted in `SNpaper.tex:471-479`: $\Delta\mu_{\text{offset}} = -0.042\ \text{mag}$ = $-0.016\ \text{mag}$ (selection function / BBC bias) + $-0.026\ \text{mag}$ (intrinsic scatter & $-0.010\ \text{mag}$ host stellar mass step) + $-0.008\ \text{mag}$ residual unexplained.
- **Unshifted SN-Only Fits (`SNpaper.tex:259-290`):**
  - Pantheon+ ($N = 1417$ retained): $\Lambda$CDM $\Omega_m = 0.333 \pm 0.018$, $\Delta\chi^2 = 1.2$ vs. Planck $\Lambda$CDM; zero improvement when freeing $(w_0, w_a)$.
  - DES5Y ($N = 1754$ retained): $\Lambda$CDM $\Omega_m = 0.354 \pm 0.017$ ($\sim 2.2\sigma$ above Planck $\Lambda$CDM, $\Delta\chi^2 = 5.1$); freeing $(w_0, w_a)$ gives $\Delta\chi^2 = 12.5$ vs. Planck $\Lambda$CDM ($\sim 3\sigma$) and $\Delta\chi^2 = 7.4$ vs. best-fit DES5Y $\Lambda$CDM ($\sim 2\sigma$).
- **Recalibrated DES5Y ($-0.04\ \text{mag}$ subtracted from $z < 0.1$ subsamples, `SNpaper.tex:414-421`):**
  - Best-fit $\Lambda$CDM $\Omega_m$ returns to near-perfect agreement with Planck $\Lambda$CDM.
  - Freeing $(w_0, w_a)$ reduces $\chi^2$ by only **$\Delta\chi^2 = 2.5$** (driven mainly by the $z \sim 1$ point), removing statistically significant evidence for dynamical dark energy.

---

## 6. Rational Brackets Ready for Wave 1 `B4` & Wave 3 `C4`

| Quantity | Dataset / Source | Exact Decimal Interval ($1\sigma$) | Exact Rational Center & Half-Width ($\mathbb{Q}$) |
| :--- | :--- | :---: | :---: |
| $H_0$ [km/s/Mpc] | ACT `P-ACT-LB2` (`2503.14452`) | $[68.16,\ 68.70]$ | $6843/100 \pm 27/100$ |
| $H_0$ [km/s/Mpc] | DESI DR2 + CMB $\Lambda$CDM (`2503.14738`) | $[67.89,\ 68.45]$ | $6817/100 \pm 28/100$ |
| $H_0$ [km/s/Mpc] | CCHP `HST+JWST` TRGB (`2408.06153`, quad. total) | $[68.45,\ 72.33]$ | $7039/100 \pm 194/100$ *(exact stat/sys/SN: $122/100, 133/100, 70/100$)* |
| $S_8$ | ACT `P-ACT-LB2` (`2503.14452`) | $[0.8051,\ 0.8193]$ | $8122/10000 \pm 71/10000$ |
| $S_8$ | KiDS-Legacy COSEBIs $E_n$ (`2503.19441`, Mode+HPDI) | $[0.794,\ 0.831]$ | $815/1000\ (+16/1000,\ -21/1000)$ |
| $(w_0, w_a)$ | DESI DR2 + CMB + Pantheon+ (`2503.14738`) | $w_0 \in [-0.893, -0.783]$, $w_a \in [-0.81, -0.40]$ | $(-838/1000 \pm 55/1000,\ -62/100\ [+22,-19]/100)$ |
| $(w_0, w_a)$ | DESI DR2 + CMB + DESY5 (`2503.14738`) | $w_0 \in [-0.809, -0.695]$, $w_a \in [-1.06, -0.63]$ | $(-752/1000 \pm 57/1000,\ -86/100\ [+23,-20]/100)$ |
| $\Delta M_{\text{zp}}$ [mag] | Efstathiou low-$z$ minus high-$z$ (`2408.07175`, conservative SE) | $[-0.0440,\ -0.0280]$ | $-360/10000 \pm 80/10000$ *(prose SE quadrature; nominal ablation $\pm 4/100$)* |

---

## 7. `G0-SPDX` Boundary Reminder

- **Zero Raw Data Bundled:** Only published scholarly summary numbers (parameter means, $1\sigma$ intervals, $\chi^2$, and magnitude offset summaries) appear in this dossier — zero bytes of raw catalogs or `spdx=null` upstream repositories are committed to `physproof-forge` or `PhysProof`.
- **Wave 3 `C4` Runtime Containment:** At Colab GPU runtime, `spdx=null` cosmology likelihood repositories must be staged exclusively under ephemeral wiped `/tmp` on a CPU-only download stage (`0` GPUs during WAN transfers) prior to FP64 A100/H100 (`JAX_ENABLE_X64=1`) sampling, with `cosmopower-jax` strictly blocked by `guards/spdx_audit.py`.
