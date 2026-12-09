import { expect, test } from '@playwright/test';
import { join } from 'path';

const SAMPLE = join(__dirname, '..', '..', 'data', 'samples', 'churn_sample.csv');
const SHOTS = join(__dirname, '..', '..', 'docs', 'smart-features');

// Smart features (19 Nov 2026): one-click dataset fix, SHAP explainability
// (global bars + per-prediction), XGBoost + SMOTE, batch prediction.
// Runs against a FRESH backend (see TESTING_GUIDE.md) and cleans up its
// dataset + project at the end. Split in two tests — one test does the
// upload + fix + train, the other the evaluation UI — so neither hits the
// 30 s per-test timeout (training + SHAP explain take seconds on CPU).

test('Fix dataset preview + apply, SMOTE option, train with XGBoost', async ({ page }) => {
  test.setTimeout(120000);
  // Upload the churn sample via the Datasets page.
  await page.goto('/datasets');
  await page.setInputFiles('input[type="file"]', SAMPLE);
  await expect(page.getByText(/Uploaded: churn_sample.csv/)).toBeVisible();

  // 1) One-click dataset fix — profile card, analyse, preview lists the dedup fix.
  await page.getByRole('button', { name: 'View profile' }).click();
  await expect(page.getByRole('heading', { name: 'Fix dataset' })).toBeVisible();
  await page.getByRole('button', { name: 'Analyse fixes' }).click();
  await expect(page.getByText('Drop duplicate rows')).toBeVisible({ timeout: 15000 });
  await expect(page.getByText(/Rows: 122 → 120/)).toBeVisible();
  await page.screenshot({ path: join(SHOTS, 'fix-preview-dark.png'), fullPage: true });

  // Apply the fix — a NEW dataset appears, the original stays.
  await page.getByRole('button', { name: 'Apply selected fixes' }).click();
  await expect(page.getByText(/Fixed dataset created: churn_sample_fixed.csv/)).toBeVisible({ timeout: 15000 });
  // The name also appears in the message above, so scope to the list item.
  await expect(page.locator('ul li', { hasText: 'churn_sample_fixed.csv' }).first()).toBeVisible();

  // 2) EDA Studio — the balance dropdown offers SMOTE; preprocess the ORIGINAL.
  await page.goto('/eda-studio');
  await page.getByRole('button', { name: 'churn_sample.csv', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'Categorical distribution' })).toBeVisible();
  const balance = page.locator('#eda-balance');
  await expect(balance.locator('option[value="smote"]')).toHaveCount(1);
  await page.getByRole('button', { name: 'Run preprocessing' }).click();
  await expect(page.getByText('Done — train/test splits and pipeline saved.')).toBeVisible({ timeout: 15000 });

  // 3) Train LogReg + RF + XGBoost in AutoML Lab — on the ORIGINAL dataset
  // (the fixed copy above was never preprocessed; the page defaults to the
  // newest dataset, so select the original explicitly).
  await page.goto('/automl-lab');
  await page.locator('#automl-dataset').selectOption({ label: 'churn_sample.csv' });
  await page.getByRole('button', { name: 'xgboost', exact: true }).click();
  await page.getByRole('button', { name: 'Train selected models' }).click();
  await expect(page.getByRole('heading', { name: 'Model comparison charts' })).toBeVisible({ timeout: 60000 });
  await expect(page.getByText('xgboost · AUC', { exact: false }).first()).toBeVisible();
});

test('SHAP bars + per-prediction, batch predict, light-theme screenshots', async ({ page }) => {
  test.setTimeout(120000);
  // 4) Experiments — SHAP global bars + per-prediction explanation.
  await page.goto('/experiments');
  await page.getByRole('button', { name: 'Evaluate' }).click();
  await expect(page.getByText('SHAP — mean |SHAP| value (global importance)')).toBeVisible({ timeout: 60000 });
  await expect(page.getByText('SHAP is available.')).toBeVisible();
  await page.getByRole('button', { name: 'Explain this row' }).click();
  await expect(page.getByText('Prediction:', { exact: false }).first()).toBeVisible({ timeout: 60000 });
  await expect(page.getByText('Green pushes the prediction up')).toBeVisible();
  await page.screenshot({ path: join(SHOTS, 'shap-dark.png'), fullPage: true });

  // 5) Model Registry — batch predict control is present.
  await page.goto('/model-registry');
  await expect(page.getByText('Batch predict (CSV)').first()).toBeVisible();
  await expect(page.getByText(/max 10,000 rows/).first()).toBeVisible();

  // Light-theme screenshots of the two new sections.
  await page.evaluate(() => localStorage.setItem('mlforge-theme', 'light'));
  await page.goto('/experiments');
  await page.getByRole('button', { name: 'Evaluate' }).click();
  await expect(page.getByText('SHAP — mean |SHAP| value (global importance)')).toBeVisible({ timeout: 60000 });
  await page.screenshot({ path: join(SHOTS, 'shap-light.png'), fullPage: true });
  await page.goto('/datasets');
  // The list is newest-first: the fixed copy is first, the original second.
  await page.getByRole('button', { name: 'View profile' }).nth(1).click();
  await expect(page.getByRole('heading', { name: 'Fix dataset' })).toBeVisible();
  await page.getByRole('button', { name: 'Analyse fixes' }).click();
  await expect(page.getByText('Drop duplicate rows')).toBeVisible({ timeout: 15000 });
  await page.screenshot({ path: join(SHOTS, 'fix-preview-light.png'), fullPage: true });

  // Cleanup: delete both datasets, then the auto-created Default Project.
  await page.goto('/datasets');
  for (const name of ['churn_sample_fixed.csv', 'churn_sample.csv']) {
    await page.getByLabel(`Delete dataset ${name}`).click();
    await page.getByRole('button', { name: 'Delete dataset', exact: true }).click();
  }
  await expect(page.getByText('No datasets yet')).toBeVisible();
  await page.goto('/');
  await expect(page.getByRole('link', { name: 'Default Project' })).toBeVisible({ timeout: 8000 });
  await page.getByLabel('Delete project Default Project').click();
  await page.getByRole('button', { name: 'Delete project', exact: true }).click();
  await expect(page.getByText('Project deleted')).toBeVisible();
  await expect(page.getByText('No projects yet')).toBeVisible();
});
