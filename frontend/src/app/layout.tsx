import type { Metadata } from 'next';
import 'katex/dist/katex.min.css';
import './globals.css';

export const metadata: Metadata = {
  title: 'Local AI Research Lab | AI Systems Research & Learning Platform',
  description: 'Local-first, uçtan uca AI sistemleri araştırma ve öğrenme laboratuvarı — Mimari & Geliştirme: Kenan AY (Kütahya-TÜRKİYE, 2026)',
  authors: [{ name: 'Kenan AY' }],
  creator: 'Kenan AY',
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="tr" className="dark">
      <body className="antialiased selection:bg-indigo-500 selection:text-white">
        {children}
      </body>
    </html>
  );
}
