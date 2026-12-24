'use client';

import React, { useCallback, useEffect, useState } from 'react';
import { Activity, CheckCircle2, Clock, Play, RefreshCw, X, XCircle } from 'lucide-react';
import { apiUrl } from '@/lib/api';
import { toast } from '@/components/ToastProvider';

interface JobRecord {
  job_id: string;
  name: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  created_at: number;
  duration_ms: number | null;
  error: string | null;
}

interface JobsDrawerProps {
  open: boolean;
  onClose: () => void;
  onActiveCountChange?: (count: number) => void;
}

export function JobsDrawer({ open, onClose, onActiveCountChange }: JobsDrawerProps) {
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [submitting, setSubmitting] = useState(false);

  const fetchJobs = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetch(apiUrl('/api/v1/jobs?limit=25'));
      if (res.ok) {
        const data = await res.json();
        const list: JobRecord[] = data.jobs || [];
        setJobs(list);
        const active = list.filter((j) => j.status === 'queued' || j.status === 'running').length;
        onActiveCountChange?.(active);
      }
    } catch {
      // ignore transient network errors when offline
    } finally {
      setLoading(false);
    }
  }, [onActiveCountChange]);

  useEffect(() => {
    if (open) {
      fetchJobs();
    }
  }, [open, fetchJobs]);

  useEffect(() => {
    const hasActive = jobs.some((j) => j.status === 'queued' || j.status === 'running');
    if (!open && !hasActive) return;
    const timer = setInterval(fetchJobs, hasActive ? 1500 : 8000);
    return () => clearInterval(timer);
  }, [open, jobs, fetchJobs]);

  const handleLaunchDemoTraining = async () => {
    setSubmitting(true);
    try {
      const res = await fetch(apiUrl('/api/v1/training/run-async'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ epochs: 2, steps_per_epoch: 4, learning_rate: 0.01 }),
      });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const data = await res.json();
      toast.info('Arka plan görevi başlatıldı', `Job ID: ${data.job_id}`);
      await fetchJobs();
    } catch (err: any) {
      toast.error('Görev başlatılamadı', err?.message || 'Bilinmeyen hata');
    } finally {
      setSubmitting(false);
    }
  };

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <div
        className="fixed inset-0 bg-slate-950/70 backdrop-blur-sm"
        onClick={onClose}
        aria-hidden="true"
      />
      <aside
        aria-label="Arka Plan Görevleri"
        className="relative z-10 w-full max-w-md h-full bg-slate-950 border-l border-slate-800 flex flex-col shadow-2xl"
      >
        <div className="flex items-center justify-between px-5 py-4 border-b border-slate-800">
          <div className="flex items-center gap-2.5">
            <Activity className="w-4 h-4 text-indigo-400" />
            <div>
              <h2 className="text-sm font-semibold text-white">Arka Plan Görevleri</h2>
              <p className="text-[11px] text-slate-400">SQLite kalıcı job kuyruğu (/api/v1/jobs)</p>
            </div>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              onClick={fetchJobs}
              className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800"
              title="Yenile"
              aria-label="Görevleri yenile"
            >
              <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} />
            </button>
            <button
              onClick={onClose}
              className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800"
              aria-label="Paneli kapat"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="p-4 border-b border-slate-800/80 bg-slate-900/40">
          <button
            onClick={handleLaunchDemoTraining}
            disabled={submitting}
            className="w-full flex items-center justify-center gap-2 px-3.5 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white text-xs font-medium transition-colors"
          >
            <Play className="w-3.5 h-3.5" />
            <span>
              {submitting ? 'Gönderiliyor...' : 'Hızlı Mini-GPT Arka Plan Eğitimi Başlat'}
            </span>
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-2.5">
          {jobs.length === 0 ? (
            <div className="text-center py-12 text-xs text-slate-500">
              Henüz kaydedilmiş arka plan görevi yok.
            </div>
          ) : (
            jobs.map((job) => {
              const badge =
                job.status === 'completed'
                  ? { cls: 'bg-emerald-500/15 text-emerald-300', icon: CheckCircle2, label: 'Tamamlandı' }
                  : job.status === 'failed'
                    ? { cls: 'bg-rose-500/15 text-rose-300', icon: XCircle, label: 'Hatalı' }
                    : { cls: 'bg-amber-500/15 text-amber-300', icon: Clock, label: job.status === 'running' ? 'Çalışıyor' : 'Kuyrukta' };
              const StatusIcon = badge.icon;
              return (
                <div
                  key={job.job_id}
                  className="p-3 rounded-xl bg-slate-900/80 border border-slate-800 space-y-1.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-medium text-white truncate">{job.name}</span>
                    <span className={`inline-flex items-center gap-1 text-[10px] font-mono px-2 py-0.5 rounded-full ${badge.cls}`}>
                      <StatusIcon className="w-3 h-3" />
                      {badge.label}
                    </span>
                  </div>
                  <div className="flex items-center justify-between text-[11px] text-slate-400 font-mono">
                    <span>#{job.job_id}</span>
                    <span>{job.duration_ms !== null ? `${job.duration_ms} ms` : '...'}</span>
                  </div>
                  {job.error && (
                    <p className="text-[11px] text-rose-300 bg-rose-950/40 border border-rose-500/20 rounded-lg p-2 break-words">
                      {job.error}
                    </p>
                  )}
                </div>
              );
            })
          )}
        </div>
      </aside>
    </div>
  );
}
