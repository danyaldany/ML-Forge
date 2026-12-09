# MLForge AI — Frontend (Phase 2)

Next.js 15 (App Router) + React 19 + TypeScript strict + Tailwind CSS, dark-first.

## Kya ban gaya (Phase 2)
- Collapsible sidebar: Overview, AI Workspace, Datasets, EDA Studio, AutoML Lab, Experiments, Model Registry, Deployment, Reports, Settings
- Top nav: search (real nav filtering), light/dark toggle, notifications (honest empty state), profile
- Overview: real counts — localStorage state se (projects/datasets/experiments/models). Koi fake number nahi.
- Project banana + activity add karna kaam karta hai (browser mein save hota hai, Phase 3 mein API se replace hoga)
- Settings: Gemini primary provider/model save hota hai; API key yahan kabhi paste nahi karni — wo backend .env mein hogi
- Baaki pages: honest placeholders — kis phase mein banega, likha hai; fake button nahi

## Run (Phase 3 ke baad verify hoga)
```bash
cd frontend
npm install
npm run dev    # http://localhost:3000
npm run typecheck
```
Note: Phase 2 mein `npm install` / build is machine par verify nahi hua — Phase 11 mein typecheck/lint/tests chalenge. Backend abhi nahi hai, is liye API calls nahi hain.
