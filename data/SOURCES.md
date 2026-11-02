# Data sources

Raw files live in `data/raw/` (gitignored, not redistributed). Each was
downloaded on **2026-11-02 02:30 UTC** (2026-11-01 evening, local time) with
`curl` from the URL below. Check a local copy with `shasum -a 256 <file>`.
The archives were unpacked into `data/raw/<name>/extracted/`.

## Datasets

| Name | File (in `data/raw/`) | Download URL | License | SHA-256 |
|---|---|---|---|---|
| UCI Bank Marketing | `uci_bank/bank+marketing.zip` | https://archive.ics.uci.edu/static/public/222/bank+marketing.zip | CC BY 4.0 | `e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4` |
| Marketing Funnel by Olist | `olist/olist.zip` | https://www.kaggle.com/api/v1/datasets/download/olistbr/marketing-funnel-olist | **CC BY-NC-SA 4.0** (non-commercial) | `d476efe8d16ab267ce10535859ed3dd2d6e186bbb50c9d405a1e7bc05c200171` |
| Hillstrom MineThatData e-mail test | `hillstrom/hillstrom.csv` | http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv | None stated (public challenge data; cite Hillstrom 2008) | `0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece` |
| Car Insurance Cold Calls | `carinsurance/carinsurance.zip` | https://www.kaggle.com/api/v1/datasets/download/kondla/carinsurance | "Unknown" on Kaggle | `584e47be68bae793e86aecf502f904936e9683a9199d30a401a35e5b2f4964dc` |
| X Education Lead Scoring | `xeducation/xeducation.zip` | https://www.kaggle.com/api/v1/datasets/download/amritachatterjee09/lead-scoring-dataset | "Unknown" on Kaggle | `0128859a6fa83d0723f0c79b6e2e12956609d7778c45a4d770c9e8895e3d06b7` |

Dataset pages:
- UCI Bank Marketing: https://archive.ics.uci.edu/dataset/222/bank+marketing (DOI 10.24432/C5K306).
  Cite Moro, Cortez & Rita (2014), *Decision Support Systems* 62:22–31.
- Olist: https://www.kaggle.com/olistbr/marketing-funnel-olist (last updated 2018-11-16).
- Hillstrom: https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html
- Car insurance: https://www.kaggle.com/kondla/carinsurance (TUM Data Mining Cup, SS 2017; description PDF included in the zip)
- X Education: https://www.kaggle.com/datasets/amritachatterjee09/lead-scoring-dataset ("UpGrad case study")

## Benchmark reports (vendor PDFs, kept locally for checking quoted numbers)

| Report | File | URL | SHA-256 |
|---|---|---|---|
| Ebsta × Pavilion, GTM Benchmarks 2025 | `benchmarks/ebsta_2025_gtm_benchmarks.pdf` | https://benchmarks.ebsta.com/hubfs/V3%202025%20Benchmark%20Report/gtm_benchmarks_digital_report.pdf | `23a0f4ed88327f0e87b3c5949732acc081cc51e954bfe4a2f3c1ff0b638e4267` |
| Ebsta × Pavilion, 2025 GTM digest: sales efficiency | `benchmarks/ebsta_2025_digest_sales_efficiency.pdf` | https://benchmarks.ebsta.com/hubfs/V3%202025%20Benchmark%20Report/2025_gtm_digest_-_sales_efficiency.pdf | `923584a1021df21c3be1c236b2432ddcca20d33f50b6274e76016b19e68a4d22` |
| Ebsta, 2024 B2B Sales Benchmarks: H1 update | `benchmarks/ebsta_2024_h1_b2b_sales_benchmarks.pdf` | https://ebsta.com/wp-content/uploads/2024/07/H1-Update-2024-B2B-Sales-Benchmarks.pdf | `0b822c5194bcde6361d9818291461cbfdd6bdba990d38292ab4d9cbf163f008a` |

The verification of every number is in `docs/SOURCE_CHECK.md`.
