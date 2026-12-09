import './globals.css';
import type { ReactNode } from 'react';
import Shell from './Shell';

export const metadata = { title: 'MLForge AI', description: 'AI/ML Engineering Automation Platform' };

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body><Shell>{children}</Shell></body>
    </html>
  );
}
