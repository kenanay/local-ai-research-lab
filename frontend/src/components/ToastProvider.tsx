'use client';

import React, { useEffect, useState } from 'react';
import { AlertCircle, CheckCircle2, Info, X } from 'lucide-react';

export type ToastType = 'success' | 'error' | 'info';

export interface ToastItem {
  id: string;
  type: ToastType;
  title: string;
  message?: string;
}

type Listener = (toast: ToastItem) => void;
const listeners = new Set<Listener>();

export function pushToast(type: ToastType, title: string, message?: string) {
  const item: ToastItem = {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    type,
    title,
    message,
  };
  listeners.forEach((fn) => fn(item));
}

export const toast = {
  success: (title: string, message?: string) => pushToast('success', title, message),
  error: (title: string, message?: string) => pushToast('error', title, message),
  info: (title: string, message?: string) => pushToast('info', title, message),
};

export function ToastContainer() {
  const [items, setItems] = useState<ToastItem[]>([]);

  useEffect(() => {
    const onToast: Listener = (item) => {
      setItems((prev) => [...prev.slice(-3), item]);
      setTimeout(() => {
        setItems((prev) => prev.filter((t) => t.id !== item.id));
      }, 4500);
    };
    listeners.add(onToast);
    return () => {
      listeners.delete(onToast);
    };
  }, []);

  if (items.length === 0) return null;

  return (
    <div
      role="status"
      aria-live="polite"
      className="fixed bottom-4 right-4 z-[60] flex flex-col gap-2 max-w-sm w-[calc(100vw-2rem)] pointer-events-none"
    >
      {items.map((t) => {
        const styles =
          t.type === 'success'
            ? 'border-emerald-500/40 bg-slate-900/95 text-emerald-200'
            : t.type === 'error'
              ? 'border-rose-500/40 bg-slate-900/95 text-rose-200'
              : 'border-indigo-500/40 bg-slate-900/95 text-indigo-200';
        const Icon =
          t.type === 'success' ? CheckCircle2 : t.type === 'error' ? AlertCircle : Info;
        return (
          <div
            key={t.id}
            className={`pointer-events-auto flex items-start gap-2.5 p-3 rounded-xl border shadow-xl backdrop-blur-md ${styles}`}
          >
            <Icon className="w-4 h-4 shrink-0 mt-0.5" />
            <div className="flex-1 min-w-0">
              <p className="text-xs font-semibold text-white">{t.title}</p>
              {t.message && <p className="text-[11px] text-slate-300 mt-0.5 break-words">{t.message}</p>}
            </div>
            <button
              onClick={() => setItems((prev) => prev.filter((x) => x.id !== t.id))}
              className="text-slate-400 hover:text-white p-0.5"
              aria-label="Bildirimi kapat"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        );
      })}
    </div>
  );
}
