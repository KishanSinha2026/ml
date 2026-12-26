import React from 'react';
import { X, Info } from 'lucide-react';
import { cn } from '../../utils/cn';

export function Card({
  className,
  children,
  ...rest
}: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={cn(
        'bg-white border border-[#E2E8F0] rounded-[10px] shadow-subtle',
        className
      )}
      {...rest}
    >
      {children}
    </div>
  );
}

interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'outline' | 'ghost' | 'danger' | 'dashed';
  size?: 'xs' | 'sm' | 'md';
}

export function Button({
  variant = 'secondary',
  size = 'sm',
  className,
  children,
  ...rest
}: ButtonProps) {
  const variants: Record<string, string> = {
    primary: 'bg-[#2563EB] text-white hover:bg-[#1D4ED8] border border-transparent shadow-subtle',
    secondary: 'bg-white text-[#0F172A] border border-[#E2E8F0] hover:bg-slate-50',
    outline: 'bg-transparent text-[#2563EB] border border-blue-200 hover:bg-blue-50',
    ghost: 'bg-transparent text-[#64748B] hover:text-[#0F172A] hover:bg-slate-100 border border-transparent',
    danger: 'bg-[#DC2626] text-white hover:bg-red-700 border border-transparent',
    dashed: 'bg-white text-[#2563EB] border border-dashed border-blue-300 hover:bg-blue-50/60',
  };
  const sizes: Record<string, string> = {
    xs: 'px-2 py-1 text-[11px] gap-1',
    sm: 'px-3 py-1.5 text-[12.5px] gap-1.5',
    md: 'px-4 py-2 text-[13px] gap-2',
  };
  return (
    <button
      type="button"
      className={cn(
        'inline-flex items-center justify-center font-medium rounded-[7px] transition-colors disabled:opacity-50 disabled:cursor-not-allowed whitespace-nowrap',
        variants[variant],
        sizes[size],
        className
      )}
      {...rest}
    >
      {children}
    </button>
  );
}

type BadgeTone = 'neutral' | 'blue' | 'green' | 'amber' | 'red' | 'slate' | 'purple' | 'indigo';

export function Badge({
  tone = 'neutral',
  className,
  children,
}: {
  tone?: BadgeTone;
  className?: string;
  children: React.ReactNode;
}) {
  const tones: Record<BadgeTone, string> = {
    neutral: 'bg-slate-100 text-slate-700 border-slate-200',
    slate: 'bg-slate-50 text-slate-600 border-slate-200',
    blue: 'bg-blue-50 text-blue-700 border-blue-200',
    indigo: 'bg-indigo-50 text-indigo-700 border-indigo-200',
    green: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    amber: 'bg-amber-50 text-amber-800 border-amber-200',
    red: 'bg-red-50 text-red-700 border-red-200',
    purple: 'bg-violet-50 text-violet-700 border-violet-200',
  };
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1 px-2 py-0.5 text-[11px] font-medium rounded-full border leading-tight whitespace-nowrap',
        tones[tone],
        className
      )}
    >
      {children}
    </span>
  );
}

export function DataTypePill({ type }: { type: string }) {
  const t = type.toUpperCase();
  const tone: BadgeTone =
    t.includes('INT')
      ? 'blue'
      : t.includes('FLOAT') || t.includes('DOUBLE') || t.includes('NUM')
        ? 'purple'
        : t.includes('DATE') || t.includes('TIME')
          ? 'green'
          : 'amber';
  return (
    <span
      className={cn(
        'inline-flex items-center px-1.5 py-0.5 text-[10px] font-semibold font-mono rounded border uppercase',
        tone === 'blue' && 'bg-blue-50 text-blue-700 border-blue-200',
        tone === 'purple' && 'bg-violet-50 text-violet-700 border-violet-200',
        tone === 'green' && 'bg-emerald-50 text-emerald-700 border-emerald-200',
        tone === 'amber' && 'bg-amber-50 text-amber-800 border-amber-200'
      )}
    >
      {t}
    </span>
  );
}

export function MetricTile({
  label,
  value,
  sub,
  tone = 'default',
  tooltip,
}: {
  label: string;
  value: string | number;
  sub?: string;
  tone?: 'default' | 'success' | 'warning' | 'error' | 'accent';
  tooltip?: string;
}) {
  const color =
    tone === 'success'
      ? 'text-[#16A34A]'
      : tone === 'warning'
        ? 'text-[#D97706]'
        : tone === 'error'
          ? 'text-[#DC2626]'
          : tone === 'accent'
            ? 'text-[#2563EB]'
            : 'text-[#0F172A]';
  return (
    <div className="bg-white border border-[#E2E8F0] rounded-[8px] px-3 py-2.5 shadow-subtle">
      <div className="flex items-center justify-between gap-1">
        <span className="text-[11px] font-medium text-[#64748B] truncate">{label}</span>
        {tooltip && (
          <span title={tooltip} className="text-slate-400 hover:text-slate-600 cursor-help">
            <Info className="w-3 h-3" />
          </span>
        )}
      </div>
      <div className={cn('text-[18px] font-semibold tabular-nums mt-0.5 leading-snug', color)}>
        {value}
      </div>
      {sub && <div className="text-[11px] text-[#64748B] mt-0.5 truncate">{sub}</div>}
    </div>
  );
}

export function TabsBar<T extends string>({
  tabs,
  active,
  onChange,
  className,
}: {
  tabs: Array<{ id: T; label: string; count?: number | string; icon?: React.ReactNode }>;
  active: T;
  onChange: (id: T) => void;
  className?: string;
}) {
  return (
    <div className={cn('flex items-center gap-1 border-b border-[#E2E8F0] overflow-x-auto', className)}>
      {tabs.map((tab) => {
        const isActive = tab.id === active;
        return (
          <button
            key={tab.id}
            type="button"
            onClick={() => onChange(tab.id)}
            className={cn(
              'relative flex items-center gap-1.5 px-3 py-2 text-[12.5px] font-medium whitespace-nowrap transition-colors border-b-2 -mb-[1px]',
              isActive
                ? 'border-[#2563EB] text-[#2563EB]'
                : 'border-transparent text-[#64748B] hover:text-[#0F172A]'
            )}
          >
            {tab.icon}
            <span>{tab.label}</span>
            {tab.count !== undefined && (
              <span
                className={cn(
                  'px-1.5 py-0.2 rounded-full text-[10.5px] font-semibold tabular-nums',
                  isActive ? 'bg-blue-50 text-blue-700' : 'bg-slate-100 text-slate-600'
                )}
              >
                {tab.count}
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}

export function Drawer({
  open,
  onClose,
  title,
  subtitle,
  width = 'w-[460px]',
  children,
}: {
  open: boolean;
  onClose: () => void;
  title: string;
  subtitle?: string;
  width?: string;
  children: React.ReactNode;
}) {
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <div className="fixed inset-0 bg-slate-900/25 backdrop-blur-[1px]" onClick={onClose} />
      <div
        className={cn(
          'relative z-10 h-full max-w-full bg-white border-l border-[#E2E8F0] shadow-drawer flex flex-col',
          width
        )}
      >
        <div className="flex items-start justify-between gap-3 px-4 py-3 border-b border-[#E2E8F0] shrink-0">
          <div className="min-w-0">
            <h3 className="text-[14px] font-semibold text-[#0F172A] truncate">{title}</h3>
            {subtitle && <p className="text-[12px] text-[#64748B] mt-0.5 truncate">{subtitle}</p>}
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1 rounded-md text-slate-400 hover:text-slate-700 hover:bg-slate-100"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
        <div className="flex-1 overflow-y-auto p-4 scrollbar-thin">{children}</div>
      </div>
    </div>
  );
}

export function DemoBadge({ label = 'Demo · Synthetic Data' }: { label?: string }) {
  return (
    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10.5px] font-semibold bg-amber-50 text-amber-800 border border-amber-200 whitespace-nowrap">
      <span className="w-1.5 h-1.5 rounded-full bg-amber-500" />
      {label}
    </span>
  );
}

export function InfoBanner({
  tone = 'amber',
  children,
  className,
}: {
  tone?: 'amber' | 'blue' | 'red' | 'green';
  children: React.ReactNode;
  className?: string;
}) {
  const styles = {
    amber: 'bg-amber-50/90 border-amber-200 text-amber-900',
    blue: 'bg-blue-50/80 border-blue-200 text-blue-900',
    red: 'bg-red-50/90 border-red-200 text-red-900',
    green: 'bg-emerald-50/90 border-emerald-200 text-emerald-900',
  };
  return (
    <div className={cn('px-3 py-2 rounded-[8px] border text-[12px] leading-snug', styles[tone], className)}>
      {children}
    </div>
  );
}
