# Campaign `C3b` Open-Access Primary-Source Audit (`arXiv:2503.20023` / `CMS-EXO-22-013` / `JHEP 12 (2025) 052`)

> **Policy & Anti-Bot Discipline (`CNL-20261214-15F6`, Gate `G1-Human`):** Strict **zero** automated requests to, scraping of, or bypass of `hepdata.net` Cloudflare Turnstile or CERN CDS Anubis proof-of-work challenges. Only official open-access primary endpoints were inspected (`arXiv:2503.20023` TeX source tarball, `cms-results.web.cern.ch` public CADI page for `EXO-22-013`, and `inspirehep.net/api/literature/2904423`).  
> **Conclusion:** **Official `CC-BY-4.0` numeric dilepton bin counts and `Combine`/`pyhf` statistical workspaces are NOT openly published outside `hepdata.net/record/ins2904423` (`DOI: 10.17182/hepdata.156848`).** Campaign `C3b` therefore remains strictly **`GATED (G1-Human)`** (`0 B` raw data bundled; awaiting one-time interactive human download + SHA-256/`ATTRIBUTION.json` pin per `campaigns/c3b_hepdata_pyhf.py`).

---

## 1. Open-Access Endpoint Inventory (Verified 2026-12-14)

| Primary Endpoint | Status | Finding | Numeric Bin / Workspace Data? |
| :--- | :---: | :--- | :---: |
| `https://arxiv.org/e-print/2503.20023` | `HTTP 200` (`705,737 B`, `CC-BY-4.0`) | Full LaTeX source (`EXO-22-013_temp.tex`, `72,561 B`, `auto_generated.bib`, `26` figure PDFs, `4` LaTeX tables). Explicitly states: *"Tabulated results are provided in the HEPData record for this analysis~\cite{HEPData}."* (`DOI: 10.17182/hepdata.156848`). | **No** *(summary tables & plot PDFs only)* |
| `https://cms-results.web.cern.ch/cms-results/public-results/publications/EXO-22-013/index.html` | `HTTP 200` (`103,871 B`) | Official CMS CADI `EXO-22-013` gallery. Static plots (`CMS-EXO-22-013_Figure_*.pdf` / `.png`) return `HTTP 200`, while all template-linked `.csv` and `.root` figure exports (`Figure_001..010.{csv,root}`) return **`HTTP 404 Not Found`**. | **No** *(all `.csv`/`.root` links return `404`)* |
| `https://inspirehep.net/api/literature/2904423` | `HTTP 200` | Confirms `JHEP 12 (2025) 052` (`DOI: 10.1007/JHEP12(2025)052`, `CC-BY-4.0`), `HEPDATA: ins2904423`, `CDS: 2928140`. Attached document is the Springer article PDF only. | **No** *(paper PDF only)* |
| `https://cds.cern.ch/record/2928140` | Anti-bot PoW gate | Gated by Anubis proof-of-work challenge (`"Making sure you're not a bot!"`); stopped immediately, zero bypass attempted. | **Gated** *(untouched)* |
| `https://www.hepdata.net/record/ins2904423` | Cloudflare Turnstile | Strictly untouched (`0` automated requests); remains gated under `G1-Human`. | **Gated (`G1-Human`)** |

---

## 2. Verbatim Primary-Source Extraction (`arXiv:2503.20023`, `EXO-22-013_temp.tex`)

### 2.1 Quantum-Number Scope Clarification (Table 1, `tab:lq_props`)
`CMS-EXO-22-013` analyzes $138\,\text{fb}^{-1}$ of $\sqrt{s} = 13\,\text{TeV}$ CMS Run 2 $pp$ data in the high-mass dimuon and dielectron spectra ($m_{\ell\ell} > 500\,\text{GeV}$), fitting differential $(m_{\ell\ell}, |y|, \cos\theta^*)$ templates with `Combine` (asymptotic `CL_s` matching Feldman–Cousins) across 8 exclusive first- and second-generation quark-lepton coupling hypotheses ($y_{eu}, y_{ed}, y_{\mu u}, y_{\mu d}$ and $g_{eu}, g_{ed}, g_{\mu u}, g_{\mu d}$) for $m_{\text{LQ}} \in [1, 5]\,\text{TeV}$:

| LQ Family (`tab:lq_props`) | $(SU(3)_C, SU(2)_L, U(1)_Y)$ | Spin | Electric Charges |
| :--- | :---: | :---: | :--- |
| $R_2$ | $(3, 2, 7/6)$ | `0` (scalar) | `5/3`, `2/3` *(RL couplings, charge `5/3` probed)* |
| $\tilde{R}_2$ | $(3, 2, 1/6)$ | `0` (scalar) | `2/3`, `-1/3` *(RL couplings, charge `2/3` probed)* |
| $U_3$ | $(3, 3, 2/3)$ | `1` (vector) | `5/3`, `2/3`, `-1/3` *(charges `2/3`, `5/3` probed)* |

> **Epistemic Scope Note:** Earlier Wave 2 planning notes mapped `C3b` generically onto the `UvZPrimeLeptoquark` scalar $S_3 = (\bar{3}, 3, 1/3)$ / vector $U_1 = (3, 1, 2/3)$ representations (whose $t$-channel $q\ell \to q\ell$ nonresonant dilepton exchange exhibits the same $y^2/m_{\text{LQ}}^2$ and $g^2/m_{\text{LQ}}^2$ high-mass scaling). In `EXO-22-013` itself, Table 1 explicitly benchmarks $R_2, \tilde{R}_2, U_3$ for first- and second-generation $ee/\mu\mu$ couplings, whereas third-generation $t$-channel leptoquarks appear in prior $\tau\tau$ literature cited in Section 1. Any future post-`G1-Human` `C3b` reinterpretation of `ins2904423` for `S3`/`U1` must explicitly document the chiral/isospin coupling mapping alongside `R2`/`Rtilde2`/`U3`.

### 2.2 Verbatim `95% CL` Coupling Exclusions ($m_{\text{LQ}} \in [1, 5]\,\text{TeV}$)
- **Section `Results` (`sec:results`):**
  - Scalar LQs (`1–5 TeV`, 100% branching fraction): couplings **`0.4–1.1`** (electrons) and **`0.3–1.0`** (muons) excluded at `95% CL`.
  - Vector LQs (`1–5 TeV`, first nonresonant $t$-channel 1st/2nd-gen limits): couplings **`0.2–0.5`** (electrons) and **`0.1–0.4`** (muons) excluded at `95% CL`.
- **Section `Summary` (`sec:summary`):**
  - Scalar LQs (`1–5 TeV`): couplings greater than **`0.4–1.3`** ($u$-quark) and **`0.3–1.0`** ($d$-quark) excluded for $e$ or $\mu$.
  - Vector LQs (`1–5 TeV`): couplings greater than **`0.3–1.4`** ($u$-quark) and **`0.1–0.5`** ($d$-quark) excluded for $e$ or $\mu$.
- **SM Consistency:** No excess is observed; all 8 scenarios are consistent with SM Drell–Yan expectations ($A_0^{\text{SM}} = 0.05$, $A_4^{\text{SM}} = 1.61$).

### 2.3 Verbatim `68% CL` Feldman–Cousins Fits at $m_{\text{LQ}} = 2.5\,\text{TeV}$ (Tables 3 & 4)

| Scenario | $A_0$ | $A_4$ | Best-Fit $y_{\text{LQ}}^2$ or $g_{\text{LQ}}^2$ | `68% CL` FC Interval |
| :--- | :---: | :---: | :--- | :---: |
| Scalar $\mu u$ (`tab:results_scalar`) | `0.02 ± 0.06` | `1.59 ± 0.07` | `-0.13 +0.14/-0.15 (stat) +0.06/-0.11 (syst)` | `[0, 0.082]` |
| Scalar $\mu d$ | `0.02 ± 0.06` | `1.60 ± 0.07` | `-0.11 +0.18/-0.20 (stat) +0.09/-0.13 (syst)` | `[0, 0.119]` |
| Scalar $eu$ | `0.07 ± 0.07` | `1.61 ± 0.08` | `-0.10 +0.15/-0.17 (stat) +0.07/-0.11 (syst)` | `[0, 0.093]` |
| Scalar $ed$ | `0.07 ± 0.07` | `1.62 ± 0.08` | `-0.09 +0.20/-0.23 (stat) +0.11/-0.13 (syst)` | `[0, 0.138]` |
| Vector $\mu u$ (`tab:results_vector`) | `0.01 ± 0.05` | `1.63 ± 0.06` | `-0.10 ± 0.02 (stat) +0.04/-0.08 (syst)` | `[0, 0.029]` |
| Vector $\mu d$ *(destructive interf.)* | `0.01 ± 0.05` | `1.61 ± 0.06` | `+0.14 ± 0.05 (stat) +0.14/-0.07 (syst)` | `[0.036, 0.328]` |
| Vector $eu$ | `0.05 ± 0.07` | `1.66 ± 0.08` | `-0.09 ± 0.03 (stat) +0.04/-0.08 (syst)` | `[0, 0.026]` |
| Vector $ed$ *(destructive interf.)* | `0.06 ± 0.07` | `1.64 ± 0.08` | `+0.13 ± 0.06 (stat) +0.17/-0.09 (syst)` | `[0.038, 0.352]` |

---

## 3. Operational Decision
- Keep **`C3b`** strictly **`GATED (G1-Human)`** with `0` Colab CU spent and `0` Turnstile bypasses.
- Keep **`u1_lmu_ltau`** strictly on **`HOLD`** (`0` valence-quark couplings in `UvZPrimeLeptoquark/Cert.lean`, enforced by `campaigns/c3b_hepdata_pyhf.py` and guard mutant `c3b_u1_lmu_ltau_hold_disabled`).
- Whenever a human operator interactively downloads `ins2904423` (`DOI: 10.17182/hepdata.156848`) and pins its 64-hex SHA-256 + `ATTRIBUTION.json`, `campaigns/c3b_hepdata_pyhf.py::verify_g1_human_staged_workspace` is ready to run Cowan et al. (2011) one-sided profile-LLR `CL_s` evaluation immediately.
