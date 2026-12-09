import { expect, test } from '@playwright/test';
import { join } from 'path';

const SAMPLE = join(__dirname, '..', '..', 'data', 'samples', 'churn_sample.csv');
const SHOTS = join(__dirname, '..', '..', 'docs', 'dashboard-fix');

// Dashboard fix (18 Nov 2026): counts come from the backend, projects are
// created/deleted through the API, activity notes are deletable, theme
// toggle still works. Runs against a FRESH backend (empty DB) started
// manually — see TESTING_GUIDE.md.

test('dashboard shows 0 on a fresh backend', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByRole('heading', { name: 'Overview', level: 1 })).toBeVisible();
  await expect(page.getByText('No projects yet')).toBeVisible();
  const stats = page.locator('.card', { hasText: 'Total projects' });
  await expect(stats).toContainText('0');
  await expect(page.locator('.card', { hasText: 'Uploaded datasets' })).toContainText('0');
  await expect(page.locator('.card', { hasText: 'Training experiments' })).toContainText('0');
  await expect(page.locator('.card', { hasText: 'Registered models' })).toContainText('0');
  await page.screenshot({ path: join(SHOTS, 'dashboard-zero-dark.png'), fullPage: true });
});

test('create project via UI raises the count', async ({ page }) => {
  await page.goto('/');
  await page.getByLabel('New project name').fill('E2E Project');
  await page.getByRole('button', { name: 'Create project' }).click();
  await expect(page.getByText('Project "E2E Project" created.')).toBeVisible();
  await expect(page.locator('.card', { hasText: 'Total projects' })).toContainText('1');
  await expect(page.getByRole('link', { name: 'E2E Project' })).toBeVisible();
  await page.screenshot({ path: join(SHOTS, 'dashboard-dark.png'), fullPage: true });
});

test('upload dataset raises the dataset count', async ({ page }) => {
  await page.goto('/datasets');
  await page.setInputFiles('input[type="file"]', SAMPLE);
  await expect(page.getByText(/Uploaded: churn_sample.csv/)).toBeVisible();
  await page.goto('/');
  await expect(page.locator('.card', { hasText: 'Uploaded datasets' })).toContainText('1');
});

test('delete dataset via UI drops the count', async ({ page }) => {
  await page.goto('/datasets');
  await expect(page.getByText('churn_sample.csv')).toBeVisible();
  await page.getByLabel('Delete dataset churn_sample.csv').click();
  await page.getByRole('button', { name: 'Delete dataset', exact: true }).click();
  await expect(page.getByText('Dataset deleted')).toBeVisible();
  await expect(page.getByText('No datasets yet')).toBeVisible();
  await page.goto('/');
  await expect(page.locator('.card', { hasText: 'Uploaded datasets' })).toContainText('0');
});

test('activity note can be added and deleted', async ({ page }) => {
  await page.goto('/');
  await page.getByLabel('Activity note').fill('E2E test note');
  await page.getByRole('button', { name: 'Add note' }).click();
  await expect(page.getByText('E2E test note')).toBeVisible();
  await page.getByLabel('Delete activity note').click();
  await page.getByRole('button', { name: 'Delete note', exact: true }).click();
  await expect(page.getByText('E2E test note')).toHaveCount(0);
});

test('delete project via UI drops the count to 0', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByRole('link', { name: 'E2E Project' })).toBeVisible();
  await page.getByLabel('Delete project E2E Project').click();
  await page.getByRole('button', { name: 'Delete project', exact: true }).click();
  await expect(page.getByText('Project deleted')).toBeVisible();
  await expect(page.locator('.card', { hasText: 'Total projects' })).toContainText('0');
  await expect(page.getByText('No projects yet')).toBeVisible();
});

test('theme toggle still works', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('button', { name: 'Toggle theme' }).click();
  await expect(page.locator('html')).toHaveClass(/light/);
  await page.screenshot({ path: join(SHOTS, 'dashboard-light.png'), fullPage: true });
  await page.getByRole('button', { name: 'Toggle theme' }).click();
  await expect(page.locator('html')).not.toHaveClass(/light/);
});
