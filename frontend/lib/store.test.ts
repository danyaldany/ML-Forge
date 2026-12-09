import { describe, expect, it } from 'vitest';
import { apiBase, loadState } from './store';
import { emptyState } from '@/types';

describe('apiBase', () => {
  it('defaults to localhost:8000 when no env is set', () => {
    delete process.env.NEXT_PUBLIC_API_URL;
    expect(apiBase()).toBe('http://localhost:8000');
  });
  it('uses NEXT_PUBLIC_API_URL when set', () => {
    process.env.NEXT_PUBLIC_API_URL = 'http://127.0.0.1:8010';
    expect(apiBase()).toBe('http://127.0.0.1:8010');
    delete process.env.NEXT_PUBLIC_API_URL;
  });
});

describe('loadState', () => {
  it('returns empty state on the server (no window)', () => {
    expect(loadState()).toEqual(emptyState);
  });
});
