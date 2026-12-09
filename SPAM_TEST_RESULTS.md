# Spam Dataset Test — Results Note (14 Nov 2026)

Dani ka Kaggle spam/ham dataset (`spam_ham_dataset.csv`) astro ki machine par
MLForge AI (backend port 8014) mein test kiya. Teeno runs ke real numbers neeche hain.

## Dataset facts (file se seedha check kiya)

- **Rows:** 5171 | **Columns:** `Unnamed: 0`, `label`, `text`, `label_num`
- **Label:** ham 3672, spam 1499 | **Missing:** 0 har column mein
- **Exact duplicate rows:** 0
- **Duplicate text values:** 178 (unique texts 4993)
- **`label_num` vs `label` match: 100%** — `label_num` target ki numeric copy hai
  (ham = 0, spam = 1). Yehi target leakage hai.

## Run 1 — Original file jaisi thi (Dani ke result ki reproduction)

- Project `4c88e2c2`, dataset `94a6eeb7`, experiment `4674d34f`
- Profile: 5171 rows, duplicate_rows 0
- Preprocess: 5171 → 5171, train 4136 / test 1035, **4020 features**
- Features mein **`num__label_num` maujood tha** (+ ~4018 one-hot text features)
- Logistic Regression: CV **1.000 ± 0.000**, test accuracy **1.000**, F1 **1.000**,
  ROC-AUC **1.000**, train acc **1.000**
- Confusion matrix: ham 735 sahi / 0 ghalat, spam 300 sahi / 0 ghalat (total 1035)
- **Ye Dani ke result se bilkul match karta hai** (735 + 300 = 1035) — wahi file,
  wahi 1.000. Reproduce ho gaya.
- **Wajah: `label_num` leakage.** Model ne `label_num` parh kar jawab diya.
  Duplicate messages wali theory ghalat nikli — exact duplicates 0 the.

## Run 2 — Saaf file (sirf `label` + `text`, `label_num` aur index hataye)

- Project/dataset `81fbe130`, experiment `7c67115f`
- Profile: duplicate_rows 178 (text duplicates)
- Preprocess: 5171 → 4993, train 3994 / test 999, 3994 features
- Logistic Regression: CV 0.707, test accuracy **0.707**, F1 **0.585**, ROC-AUC **0.500**
- Confusion matrix: ham 706 sahi / 0 ghalat, spam **0 sahi / 293 ghalat**
- **Spam class: precision 0.0, recall 0.0, F1 0.0** — model ne har message ko ham kaha.
- ROC-AUC 0.5 = random. Wajah: one-hot text features naye (unseen) messages par
  sab zero hote hain, model majority class par gir jata hai.
- **Sabq:** MLForge jaisa hai waisa text classification nahi kar sakta — TF-IDF nahi hai.

## Run 3 — Text se numeric features (12 features, raw text hataya)

Features: msg_len, word_count, exclaim_count, question_count, digit_count,
dollar_count, upper_ratio, has_free, has_win, has_click, url_count, caps_words.

- Project/dataset `46544d3f`, experiment `ab7456dc`
- Profile: duplicate_rows 442 (numeric feature rows jo mil gaye)
- Preprocess: 5171 → 4729, train 3783 / test 946, 12 features
- Logistic Regression: accuracy 0.828, F1 0.819, ROC-AUC 0.891
  (spam recall 0.579, spam F1 0.673)
- **Random Forest: accuracy 0.882, F1 0.880, ROC-AUC 0.941**
  (spam precision 0.830, spam recall 0.772, spam F1 0.800; ham F1 0.916)
- Confusion matrix (RF): ham 610 sahi / 46 ghalat, spam 224 sahi / 66 ghalat
- RF train acc 1.0 vs test 0.882 — gap 0.118, note "Train/test gap moderate hai"
- **Ye asli, imandari wala result hai** — deploy karne layak baseline.

## Experiment C — MLForge-ready file (`spam_mlforge_ready.csv`, attached)

Saaf, MLForge ke liye tayyar file: sirf `label` + 13 numeric text features —
msg_len, word_count, avg_word_len, digit_count, digit_ratio, upper_count,
upper_ratio, excl_count, quest_count, dollar_count, has_url, has_phone,
spam_word_count. Label numeric hai: **0 = ham, 1 = spam**. File mein 4993 rows
(3531 ham / 1462 spam), 242 duplicate rows, 0 missing.

- Astro ne is file ko bhi apni machine par poora MLForge flow chala kar verify kiya.
- Preprocess: 4993 → 4751 (dedup), train 3800 / test 951, 13 features
- Logistic Regression: CV **0.803 ± 0.014**, accuracy **0.814**, F1 **0.808**,
  ROC-AUC **0.872**, train acc 0.808
- Confusion matrix: ham 596 sahi / 63 ghalat, spam 178 sahi / 114 ghalat (total 951)
- Spam class: precision 0.739, recall 0.610, F1 0.668
- Top features: word_count, msg_len, digit_ratio
- **Ye asli baseline hai** — deploy karne se pehle TF-IDF chahiye, ye final nahi.

**Dani ke liye istemal:** `spam_mlforge_ready.csv` upload karo MLForge mein,
target = `label`, stratify ON, Logistic Regression train karo — wahi steps jo pehle kiye.

## Kia ghalat hai

1. **1.000 wala result ghalat hai** — target leakage (`label_num`). Is model ko
   kabhi deploy nahi karna; naye messages par ye fail hoga.
2. **Duplicate-messages theory ghalat thi** (astro ki pehli tashkhees) — exact
   duplicates 0 nikle. Asal wajah `label_num` hai.
3. **MLForge mein text support nahi hai** — raw text one-hot hota hai, TF-IDF nahi.
   Run 2 mein spam recall 0 aaya, ye tool ki kami hai, dataset ki nahi.
4. **Phase 7 ka overfitting note perfect score ko nahi pakadta** — Run 1 mein
   "overfitting ka koi bara ishara nahi" likha jabke model leak kar raha tha.
   Note sirf train−test gap dekhta hai; gap 0 tha kyun ke dono 1.000 the.
   Fix chahiye: perfect score (train = test = 1.000) par warning.
5. **"Best by F1" dhoka de sakta hai** — Run 2 mein F1 0.585 dikhaya jabke spam
   class ka F1 0 tha (weighted F1). Class-wise report dekhna zaroori hai.

## Kia ghalat nahi hai (theek hai)

1. **MLForge ka pipeline theek chala** — upload, profile, preprocess (split pehle,
   leakage-free design), train, evaluate — sab real numbers, kuch fake nahi.
2. **Duplicate detection theek hai** — 178 text duplicates sahi pakde.
3. **Stratified split theek hai** — test mein ham/spam ratio barabar raha.
4. **Numeric features se real result mila** — RF F1 0.880, ROC-AUC 0.941.
5. **Confusion matrix aur class-wise report sahi hain** — inhi se leakage aur
   Run 2 ki asal kahani samne aayi.

## Aage kia karna hai

- Is dataset ke liye: `label_num` hatao, numeric text features use karo →
  Run 3 wala RF model (F1 0.880) registry mein stage karke deployment package banao.
- Asli hal: **TF-IDF text features add karna** — MLForge mein naya kaam,
  Dani ki approval se (phased rule).
- Phase 7 note fix: perfect score par warning — Dani ki approval se.

## Evidence files

- `spam_test_run1.py` + `spam_test_run1_results.json` (Run 1, original file)
- `spam_test_run23.py` + `spam_test_run23_results.json` (Run 2 + Run 3)
- Original dataset: `~/workspace/user/files/spam_ham_dataset.csv`
- Cleaned test files: `/tmp/spam_clean.csv`, `/tmp/spam_features.csv`
