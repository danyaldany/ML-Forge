import { expect, test } from '@playwright/test';
import { join } from 'path';

const SAMPLE = join(__dirname, '..', '..', 'data', 'samples', 'churn_sample.csv');

// EDA display fix (18 Nov 2026): the profile renders as bars, a sortable
// table and a heatmap, and the preprocessing summary as grouped features —
// never raw JSON dumps or comma-separated feature lists. Runs against a
// FRESH backend (see TESTING_GUIDE.md). The suite runs with one worker in
// this environment; like dashboard.spec.ts it mutates backend state and
// cleans up its dataset at the end.

test('EDA Studio profile has no raw JSON dumps', async ({ page }) => {
  await page.goto('/datasets');
  await page.setInputFiles('input[type="file"]', SAMPLE);
  await expect(page.getByText(/Uploaded: churn_sample.csv/)).toBeVisible();
  await page.goto('/eda-studio');
  await page.getByRole('button', { name: 'churn_sample.csv' }).click();
  await expect(page.getByRole('heading', { name: 'Categorical distribution' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Sort by Unique values' }).first()).toBeVisible();
  await expect(page.getByText('3 unique values', { exact: true })).toBeVisible(); // plan
  await expect(page.getByRole('heading', { name: 'Correlation (numeric)' })).toBeVisible();
  const body = page.locator('body');
  await expect(body).not.toContainText('{"basic"');
  await expect(body).not.toContainText('"monthly_spend":');
});

test('preprocessing summary shows grouped features, not a comma dump', async ({ page }) => {
  await page.goto('/eda-studio');
  await page.getByRole('button', { name: 'churn_sample.csv' }).click();
  await expect(page.getByRole('heading', { name: 'Categorical distribution' })).toBeVisible();
  // Target defaults to 'churned'; balance defaults to none.
  await page.getByRole('button', { name: 'Run preprocessing' }).click();
  await expect(page.getByText('Done — train/test splits and pipeline saved.')).toBeVisible();
  await expect(page.getByText('6 features', { exact: true })).toBeVisible();
  await expect(page.getByText('Numeric — 3 columns')).toBeVisible();
  await expect(page.getByText('plan — 3 categories (one-hot)')).toBeVisible();
  await expect(page.getByText('Stratified split')).toBeVisible();
  const body = page.locator('body');
  await expect(body).not.toContainText('num__age,');
  await expect(body).not.toContainText('Stratified: true');
  // Cleanup: delete the dataset, then the auto-created Default Project,
  // so dashboard counts return to 0. The link expect auto-waits for the
  // dashboard's project list to load — a bare count() would race it.
  await page.goto('/datasets');
  await page.getByLabel('Delete dataset churn_sample.csv').click();
  await page.getByRole('button', { name: 'Delete dataset', exact: true }).click();
  await expect(page.getByText('No datasets yet')).toBeVisible();
  await page.goto('/');
  await expect(page.getByRole('link', { name: 'Default Project' })).toBeVisible({ timeout: 8000 });
  await page.getByLabel('Delete project Default Project').click();
  await page.getByRole('button', { name: 'Delete project', exact: true }).click();
  await expect(page.getByText('Project deleted')).toBeVisible();
  await expect(page.getByText('No projects yet')).toBeVisible();
});
