import React, { useEffect, useState } from 'react';
import { NavLink, useLocation, useNavigate } from 'react-router-dom';
import {
  LayoutDashboard,
  FolderKanban,
  Database,
  FlaskConical,
  Cpu,
  PackageCheck,
  Rocket,
  Activity,
  Server,
  Settings,
  Bell,
  HelpCircle,
  ChevronRight,
  Sparkles,
  PanelLeftClose,
  PanelLeftOpen,
  Building2,
  CheckCircle2,
} from 'lucide-react';
import { useAutoMLStore } from '../stores/useAutoMLStore';
import { Badge, Button, Drawer, DemoBadge } from '../components/ui/primitives';
import { cn } from '../utils/cn';

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: LayoutDashboard },
  { to: '/projects', label: 'AutoML Projects', icon: FolderKanban },
  { to: '/data-assets', label: 'Data Assets', icon: Database },
  { to: '/experiments', label: 'Experiments', icon: FlaskConical },
  { to: '/training-jobs', label: 'Training Jobs', icon: Cpu },
  { to: '/registry', label: 'Model Registry', icon: PackageCheck },
  { to: '/deployments', label: 'Deployments', icon: Rocket },
  { to: '/monitoring', label: 'Monitoring', icon: Activity },
  { to: '/compute', label: 'Compute', icon: Server },
  { to: '/settings', label: 'Settings', icon: Settings },
];

export function AppLayout({ children }: { children: React.ReactNode }) {
  const [collapsed, setCollapsed] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);
  const location = useLocation();
  const navigate = useNavigate();

  const {
    organization,
    setOrganization,
    projectName,
    mcpTraces,
    aiDrawerOpen,
    setAiDrawerOpen,
    alerts,
    backendConnected,
    backendHealth,
    connectBackend,
  } = useAutoMLStore();

  useEffect(() => {
    connectBackend();
  }, [connectBackend]);

  const openAlerts = alerts.filter((a) => a.status === 'Open').length;

  const routeLabel = (() => {
    if (location.pathname.startsWith('/workspace')) return 'AutoML Studio';
    const found = NAV_ITEMS.find((n) => (n.to === '/' ? location.pathname === '/' : location.pathname.startsWith(n.to)));
    return found?.label ?? 'Overview';
  })();

  return (
    <div className="min-h-screen flex bg-[#F8FAFC] text-[#0F172A]">
      {/* Dark Enterprise Sidebar (#0F172A) */}
      <aside
        className={cn(
          'bg-[#0F172A] text-slate-300 flex flex-col shrink-0 sticky top-0 h-screen transition-all duration-150 border-r border-slate-800 z-30',
          collapsed ? 'w-[60px]' : 'w-[228px]'
        )}
      >
        <div className="h-[52px] flex items-center justify-between px-3 border-b border-slate-800/80">
          <div className="flex items-center gap-2 min-w-0">
            <div className="w-7 h-7 rounded-[7px] bg-[#2563EB] text-white flex items-center justify-center font-bold text-[13px] shrink-0">
              P
            </div>
            {!collapsed && (
              <div className="min-w-0">
                <div className="text-[13.5px] font-semibold text-white leading-none truncate">ProvAI AutoML</div>
                <div className="text-[10px] text-slate-400 mt-0.5 truncate">Enterprise ML Platform</div>
              </div>
            )}
          </div>
          <button
            type="button"
            onClick={() => setCollapsed((c) => !c)}
            className="p-1 text-slate-400 hover:text-white rounded"
            title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            {collapsed ? <PanelLeftOpen className="w-3.5 h-3.5" /> : <PanelLeftClose className="w-3.5 h-3.5" />}
          </button>
        </div>

        {/* Primary CTA to jump straight to active AutoML studio */}
        <div className="p-2.5">
          <button
            type="button"
            onClick={() => navigate('/workspace')}
            className={cn(
              'w-full flex items-center justify-center gap-2 bg-[#2563EB] hover:bg-[#1D4ED8] text-white text-[12px] font-medium rounded-[7px] py-2 px-2.5 transition-colors',
              collapsed && 'px-0'
            )}
            title="Open AutoML Workspace"
          >
            <Sparkles className="w-3.5 h-3.5 shrink-0" />
            {!collapsed && <span>Open AutoML Studio</span>}
          </button>
        </div>

        <nav className="flex-1 overflow-y-auto px-2 py-1 space-y-0.5 scrollbar-thin">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === '/'}
                className={({ isActive }) =>
                  cn(
                    'flex items-center gap-2.5 px-2.5 py-2 rounded-[7px] text-[12.5px] font-medium transition-colors',
                    isActive
                      ? 'bg-[#1E293B] text-white'
                      : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/60',
                    collapsed && 'justify-center px-0'
                  )
                }
                title={item.label}
              >
                <Icon className="w-4 h-4 shrink-0" />
                {!collapsed && <span className="truncate">{item.label}</span>}
                {!collapsed && item.label === 'Monitoring' && openAlerts > 0 && (
                  <span className="ml-auto px-1.5 py-0.2 rounded-full bg-amber-500/20 text-amber-300 text-[10px] font-semibold">
                    {openAlerts}
                  </span>
                )}
              </NavLink>
            );
          })}
        </nav>

        <div className="p-2.5 border-t border-slate-800/80">
          {!collapsed ? (
            <div className="flex items-center gap-2.5 px-2 py-1.5 rounded-[7px] bg-slate-800/50">
              <div className="w-7 h-7 rounded-full bg-blue-600 text-white text-[11px] font-semibold flex items-center justify-center shrink-0">
                PS
              </div>
              <div className="min-w-0">
                <div className="text-[12px] font-medium text-white truncate">Prateek Sharma</div>
                <div className="text-[10.5px] text-slate-400 truncate">Principal ML Lead</div>
              </div>
            </div>
          ) : (
            <div className="w-7 h-7 mx-auto rounded-full bg-blue-600 text-white text-[11px] font-semibold flex items-center justify-center">
              PS
            </div>
          )}
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Global Header */}
        <header className="h-[52px] bg-white border-b border-[#E2E8F0] px-4 flex items-center justify-between gap-3 sticky top-0 z-20">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="flex items-center gap-1.5 text-[12px] text-[#64748B] shrink-0">
              <Building2 className="w-3.5 h-3.5 text-slate-400" />
              <select
                value={organization}
                onChange={(e) => setOrganization(e.target.value)}
                className="bg-transparent font-medium text-[#0F172A] focus:outline-none cursor-pointer max-w-[190px] truncate"
              >
                <option>Acme Enterprise Analytics</option>
                <option>FinServ Risk Group</option>
                <option>Retail Growth Labs</option>
              </select>
            </div>
            <ChevronRight className="w-3.5 h-3.5 text-slate-300 shrink-0" />
            <button
              type="button"
              onClick={() => navigate('/projects')}
              className="text-[12px] font-medium text-[#0F172A] hover:text-[#2563EB] truncate max-w-[200px]"
            >
              {projectName}
            </button>
            <ChevronRight className="w-3.5 h-3.5 text-slate-300 shrink-0" />
            <span className="text-[12px] text-[#64748B] truncate">{routeLabel}</span>
            {backendConnected ? (
              <Badge tone="green">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" />
                Live Backend · {backendHealth?.mlflow?.available ? 'MLflow Ready' : 'Sklearn Ready'}
              </Badge>
            ) : (
              <DemoBadge />
            )}
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <Button
              variant="outline"
              size="xs"
              onClick={() => setAiDrawerOpen(true)}
              className="gap-1"
            >
              <Sparkles className="w-3 h-3" />
              MCP Trace ({mcpTraces.length})
            </Button>
            <button
              type="button"
              onClick={() => navigate('/monitoring')}
              className="relative p-1.5 rounded-[7px] text-[#64748B] hover:bg-slate-100 hover:text-[#0F172A]"
              title="Notifications & Monitoring Alerts"
            >
              <Bell className="w-4 h-4" />
              {openAlerts > 0 && (
                <span className="absolute top-1 right-1 w-2 h-2 rounded-full bg-[#D97706]" />
              )}
            </button>
            <button
              type="button"
              onClick={() => setHelpOpen(true)}
              className="p-1.5 rounded-[7px] text-[#64748B] hover:bg-slate-100 hover:text-[#0F172A]"
              title="Architecture & Demo Mode Help"
            >
              <HelpCircle className="w-4 h-4" />
            </button>
          </div>
        </header>

        <main className="flex-1 min-w-0">{children}</main>
      </div>

      {/* MCP Tool Execution Trace Drawer */}
      <Drawer
        open={aiDrawerOpen}
        onClose={() => setAiDrawerOpen(false)}
        title="MCP Orchestration & Tool Trace"
        subtitle="Steps 1–2 use REST APIs · Steps 3–9 invoke deterministic Python services via MCP"
        width="w-[460px]"
      >
        <div className="space-y-2.5">
          <div className="bg-blue-50/70 border border-blue-200 rounded-[8px] p-2.5 text-[11.5px] text-blue-900">
            <strong>Security Guardrail:</strong> No raw enterprise rows or database credentials are transmitted to external LLMs. Only approved metadata, aggregates, and typed tool schemas cross the MCP boundary.
          </div>
          {mcpTraces.map((tr) => (
            <div key={tr.id} className="border border-[#E2E8F0] rounded-[8px] p-2.5 bg-white">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-[11.5px] font-semibold text-[#0F172A]">{tr.toolName}</span>
                <div className="flex items-center gap-1.5">
                  <Badge tone={tr.status === 'warning' ? 'amber' : tr.status === 'running' ? 'blue' : 'green'}>
                    {tr.status}
                  </Badge>
                  <span className="text-[10.5px] text-slate-500 tabular-nums">{tr.latencyMs} ms</span>
                </div>
              </div>
              <p className="text-[11.5px] text-[#64748B] mt-1">{tr.summary}</p>
              <div className="flex items-center justify-between text-[10px] font-mono text-slate-400 mt-1.5">
                <span>module: {tr.module}</span>
                <span>{tr.executionId} · {tr.timestamp}</span>
              </div>
            </div>
          ))}
        </div>
      </Drawer>

      {/* Help Drawer */}
      <Drawer
        open={helpOpen}
        onClose={() => setHelpOpen(false)}
        title="ProvAI AutoML — Phase 1 Guide"
        subtitle="Interactive UI Prototype with Synthetic Demo Data"
      >
        <div className="space-y-3 text-[12.5px] text-slate-700">
          <p>
            This Phase 1 build implements the complete 9-stage enterprise AutoML workflow grouped into <strong>5 Workspaces</strong>:
          </p>
          <ul className="space-y-1.5 pl-4 list-disc">
            <li><strong>Data Setup (Steps 1–3):</strong> Database Connectors (REST), Schema & Table Explorer + Join Builder (REST), and Model Configuration (MCP).</li>
            <li><strong>Data Intelligence (Step 4):</strong> Unified EDA, Correlation Heatmap + VIF + Leakage Detection, Preprocessing, and Feature Engineering.</li>
            <li><strong>Training Studio (Steps 5–6):</strong> Quick/Guided/Advanced config, Split visual, Optuna tuning, and live runner simulation.</li>
            <li><strong>Model Intelligence (Step 7):</strong> Interactive Leaderboard, Model Health (Underfitting/Overfitting), Bias–Variance, Explainability, Improvement Engine, and Champion Selection.</li>
            <li><strong>Model Lifecycle (Steps 8–9):</strong> MLflow-style Registry & Approvals, REST/Batch Deployments, and Evidently-style Drift Monitoring.</li>
          </ul>
          <div className="bg-amber-50 border border-amber-200 rounded-[8px] p-2.5 text-[12px] text-amber-900">
            <strong>Transparency Notice:</strong> EDA distributions, correlation matrices, VIF scores, and preprocessing previews are dynamically computed in-browser from a deterministic 600-row synthetic <code>sales.customers</code> dataset. Initial leaderboard metrics reflect the explicitly supplied demonstration figures.
          </div>
          <div className="flex items-center gap-2 text-emerald-700 text-[12px] font-medium">
            <CheckCircle2 className="w-4 h-4" /> All selections persist immediately in session state.
          </div>
        </div>
      </Drawer>
    </div>
  );
}
