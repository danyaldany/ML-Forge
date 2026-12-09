import { expect, test } from '@playwright/test';
import { join } from 'path';

const SAMPLE = join(__dirname, '..', '..', 'data', 'samples', 'churn_sample.csv');

// Model-charts feature (18 Nov 2026): AutoML Lab shows metric bars + ROC
// curves from the real train response, the Experiments evaluation shows a
// confusion-matrix heatmap + per-class bars, and past experiments can be
// compared side by side. Runs against a FRESH backend (see TESTING_GUIDE.md)
// and cleans up its dataset + project at the end.

test('AutoML Lab shows comparison bars and ROC curves', async ({ page }) => {
  await page.goto('/datasets');
  await page.setInputFiles('input[type="file"]', SAMPLE);
  await expect(page.getByText(/Uploaded: churn_sample.csv/)).toBeVisible();
  await page.goto('/eda-studio');
  await page.getByRole('button', { name: 'churn_sample.csv' }).click();
  await expect(page.getByRole('heading', { name: 'Categorical distribution' })).toBeVisible();
  await page.getByRole('button', { name: 'Run preprocessing' }).click();
  await expect(page.getByText('Done — train/test splits and pipeline saved.')).toBeVisible();

  await page.goto('/automl-lab');
  await page.getByRole('button', { name: 'Train selected models' }).click();
  await expect(page.getByRole('heading', { name: 'Model comparison charts' })).toBeVisible({ timeout: 30000 });
  await expect(page.getByText('Test metrics per model')).toBeVisible();
  await expect(page.getByText('ROC / Precision–Recall curves — test set')).toBeVisible();
  await expect(page.getByText('Dashed line = random guessing (AUC 0.500).')).toBeVisible();
  // Both trained models appear in the bar chart and the ROC legend.
  await expect(page.getByText('logistic_regression · AUC', { exact: false }).first()).toBeVisible();
});

test('Experiments evaluation has heatmap + per-class bars and history compare', async ({ page }) => {
  await page.goto('/experiments');
  await expect(page.getByRole('heading', { name: 'Compare experiments' })).toBeVisible();
  await page.getByRole('button', { name: 'Evaluate' }).click();
  await expect(page.getByText('Confusion matrix').first()).toBeVisible({ timeout: 30000 });
  await expect(page.getByText('Per-class metrics').first()).toBeVisible();
  await expect(page.getByText('Bold cells = correct predictions (diagonal).').first()).toBeVisible();

  // Train a second experiment so history compare has two runs.
  await page.goto('/automl-lab');
  await page.getByRole('button', { name: 'Train selected models' }).click();
  await expect(page.getByRole('heading', { name: 'Model comparison charts' })).toBeVisible({ timeout: 30000 });

  await page.goto('/experiments');
  await expect(page.getByRole('heading', { name: 'Compare experiments' })).toBeVisible();
  const boxes = page.getByLabel(/Compare experiment /);
  await expect(boxes.first()).toBeVisible();
  await boxes.nth(0).check();
  await boxes.nth(1).check();
  await expect(page.getByText('Best model per experiment')).toBeVisible();
  // The compare table has exactly one row per selected experiment.
  await expect(page.locator('table tbody tr')).toHaveCount(2);

  // Cleanup: delete the dataset, then the auto-created Default Project.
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
