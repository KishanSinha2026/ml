import React, { useEffect, useState } from 'react';
import { NavLink, useLocation, useNavigate } from 'react-router-dom';
import {
  LayoutGrid,
  Compass,
  FlaskConical,
  Package,
  Download,
  ChevronDown,
  ChevronRight,
  Menu,
  Bell,
  HelpCircle,
  Sparkles,
  CheckCircle2,
  Server,
} from 'lucide-react';
import { useAutoMLStore } from '../stores/useAutoMLStore';
import { Badge, Button, Drawer } from '../components/ui/primitives';
import { McpAssistantDrawer } from '../components/McpAssistantDrawer';
import { cn } from '../utils/cn';

interface NavGroup {
  id: string;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
  items: Array<{ to: string; label: string }>;
}

const NAV_GROUPS: NavGroup[] = [
  {
    id: 'discover',
    label: 'Discover',
    icon: Compass,
    items: [
      { to: '/industries', label: 'Explore industries' },
      { to: '/generic-models', label: 'Generic models' },
      { to: '/data-assets', label: 'Available data assets' },
    ],
  },
  {
    id: 'build',
    label: 'Build',
    icon: FlaskConical,
    items: [
      { to: '/create', label: 'Create experiment' },
      { to: '/projects', label: 'All experiments' },
      { to: '/training-jobs', label: 'Training jobs' },
      { to: '/experiments', label: 'Model comparison' },
    ],
  },
  {
    id: 'registry',
    label: 'Registry',
    icon: Package,
    items: [
      { to: '/registry', label: 'Registered models' },
    ],
  },
  {
    id: 'deploy',
    label: 'Deploy',
    icon: Download,
    items: [
      { to: '/deployments', label: 'Deployments' },
      { to: '/monitoring', label: 'Monitoring' },
    ],
  },
  {
    id: 'system',
    label: 'System',
    icon: Server,
    items: [
      { to: '/compute', label: 'Compute' },
      { to: '/settings', label: 'Settings' },
    ],
  },
];

export function AppLayout({ children }: { children: React.ReactNode }) {
  const [collapsed, setCollapsed] = useState(false);
  const [openGroups, setOpenGroups] = useState<Record<string, boolean>>({
    discover: true,
    build: true,
    registry: true,
    deploy: true,
    system: false,
  });
  const [helpOpen, setHelpOpen] = useState(false);
  const location = useLocation();
  const navigate = useNavigate();

  const {
    modelName,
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

  const toggleGroup = (id: string) =>
    setOpenGroups((prev) => ({ ...prev, [id]: !prev[id] }));

  const breadcrumbs = (() => {
    const p = location.pathname;
    if (p === '/') return ['AutoML Studio', 'Overview'];
    if (p.startsWith('/workspace')) return ['AutoML Studio', 'Build', 'Create experiment', modelName || 'Experiment'];
    if (p.startsWith('/create')) return ['AutoML Studio', 'Build', 'Create experiment'];
    if (p.startsWith('/projects')) return ['AutoML Studio', 'Build', 'All experiments'];
    if (p.startsWith('/industries')) return ['AutoML Studio', 'Discover', 'Explore industries'];
    if (p.startsWith('/generic-models')) return ['AutoML Studio', 'Discover', 'Generic models'];
    if (p.startsWith('/data-assets')) return ['AutoML Studio', 'Discover', 'Available data assets'];
    if (p.startsWith('/training-jobs')) return ['AutoML Studio', 'Build', 'Training jobs'];
    if (p.startsWith('/experiments')) return ['AutoML Studio', 'Build', 'Model comparison'];
    if (p.startsWith('/registry')) return ['AutoML Studio', 'Registry', 'Registered models'];
    if (p.startsWith('/deployments')) return ['AutoML Studio', 'Deploy', 'Deployments'];
    if (p.startsWith('/monitoring')) return ['AutoML Studio', 'Deploy', 'Monitoring'];
    if (p.startsWith('/compute')) return ['AutoML Studio', 'System', 'Compute'];
    if (p.startsWith('/settings')) return ['AutoML Studio', 'System', 'Settings'];
    return ['AutoML Studio'];
  })();

  return (
    <div className="min-h-screen flex bg-[#F8FAFC] text-[#0F172A]">
      {/* Crisp Light AutoML Studio V2 Sidebar */}
      <aside
        className={cn(
          'bg-white text-[#334155] flex flex-col shrink-0 sticky top-0 h-screen transition-all duration-150 border-r border-[#E2E8F0] z-30',
          collapsed ? 'w-[58px]' : 'w-[228px]'
        )}
      >
        <div className="h-[52px] flex items-center justify-between px-4 border-b border-[#E2E8F0]">
          {!collapsed && (
            <button
              type="button"
              onClick={() => navigate('/')}
              className="text-[15px] font-bold text-[#0F172A] tracking-tight truncate"
            >
              AutoML Studio
            </button>
          )}
          <button
            type="button"
            onClick={() => setCollapsed((c) => !c)}
            className="p-1.5 text-slate-500 hover:text-[#0F172A] hover:bg-slate-100 rounded-[6px] mx-auto sm:mx-0"
            title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            <Menu className="w-4 h-4" />
          </button>
        </div>

        <nav className="flex-1 overflow-y-auto px-2.5 py-3 space-y-1 scrollbar-thin">
          <NavLink
            to="/"
            end
            className={({ isActive }) =>
              cn(
                'flex items-center gap-2.5 px-2.5 py-2 rounded-[7px] text-[13px] font-medium transition-colors',
                isActive
                  ? 'bg-[#EEF2FF] text-[#2563EB]'
                  : 'text-[#334155] hover:bg-slate-100 hover:text-[#0F172A]',
                collapsed && 'justify-center px-0'
              )
            }
            title="Overview"
          >
            <LayoutGrid className="w-4 h-4 shrink-0" />
            {!collapsed && <span>Overview</span>}
          </NavLink>

          <div className="pt-1 space-y-1">
            {NAV_GROUPS.map((group) => {
              const Icon = group.icon;
              const isOpen = !!openGroups[group.id];
              return (
                <div key={group.id}>
                  <button
                    type="button"
                    onClick={() => {
                      if (collapsed) {
                        navigate(group.items[0].to);
                      } else {
                        toggleGroup(group.id);
                      }
                    }}
                    className={cn(
                      'w-full flex items-center gap-2.5 px-2.5 py-2 rounded-[7px] text-[13px] font-semibold text-[#0F172A] hover:bg-slate-100 transition-colors',
                      collapsed && 'justify-center px-0'
                    )}
                    title={group.label}
                  >
                    <Icon className="w-4 h-4 shrink-0 text-[#334155]" />
                    {!collapsed && (
                      <>
                        <span className="flex-1 text-left truncate">{group.label}</span>
                        {isOpen ? (
                          <ChevronDown className="w-3.5 h-3.5 text-slate-400" />
                        ) : (
                          <ChevronRight className="w-3.5 h-3.5 text-slate-400" />
                        )}
                      </>
                    )}
                  </button>

                  {!collapsed && isOpen && (
                    <div className="mt-0.5 space-y-0.5 pl-6 pr-1">
                      {group.items.map((item) => (
                        <NavLink
                          key={item.to}
                          to={item.to}
                          className={({ isActive }) =>
                            cn(
                              'flex items-center justify-between px-2.5 py-1.5 rounded-[7px] text-[12.5px] font-medium transition-colors',
                              isActive
                                ? 'bg-[#EEF2FF] text-[#2563EB]'
                                : 'text-[#475569] hover:bg-slate-100 hover:text-[#0F172A]'
                            )
                          }
                        >
                          <span className="truncate">{item.label}</span>
                          {item.label === 'Monitoring' && openAlerts > 0 && (
                            <span className="px-1.5 py-0.2 rounded-full bg-amber-100 text-amber-800 text-[10px] font-semibold">
                              {openAlerts}
                            </span>
                          )}
                        </NavLink>
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </nav>

        <div className="p-3 border-t border-[#E2E8F0]">
          {!collapsed ? (
            <div className="flex items-center gap-2 text-[11px]">
              <span
                className={cn(
                  'w-2 h-2 rounded-full shrink-0',
                  backendConnected ? 'bg-[#16A34A]' : 'bg-[#DC2626]'
                )}
              />
              <span className="text-[#64748B] truncate">
                {backendConnected
                  ? `API Live · ${backendHealth?.mlflow?.available ? 'MLflow Connected' : 'Local Engine'}`
                  : 'Backend Offline'}
              </span>
            </div>
          ) : (
            <div
              className={cn(
                'w-2.5 h-2.5 rounded-full mx-auto',
                backendConnected ? 'bg-[#16A34A]' : 'bg-[#DC2626]'
              )}
              title={backendConnected ? 'Backend Connected' : 'Backend Offline'}
            />
          )}
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Global Breadcrumb Header */}
        <header className="h-[52px] bg-white border-b border-[#E2E8F0] px-5 flex items-center justify-between gap-3 sticky top-0 z-20">
          <div className="flex items-center gap-1.5 min-w-0 text-[12.5px]">
            {breadcrumbs.map((crumb, idx) => (
              <React.Fragment key={`${crumb}-${idx}`}>
                {idx > 0 && <span className="text-slate-300 px-0.5">/</span>}
                <span
                  className={cn(
                    'truncate',
                    idx === breadcrumbs.length - 1
                      ? 'font-semibold text-[#0F172A]'
                      : 'text-[#64748B]'
                  )}
                >
                  {crumb}
                </span>
              </React.Fragment>
            ))}
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {backendConnected ? (
              <Badge tone="green">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" />
                Live Backend{backendHealth?.mlflow?.available ? ' · MLflow' : ''}
              </Badge>
            ) : (
              <Badge tone="red">Backend Offline</Badge>
            )}
            <Button
              variant="outline"
              size="xs"
              onClick={() => setAiDrawerOpen(true)}
              className="gap-1"
            >
              <Sparkles className="w-3 h-3" />
              ProvAI Suggestion ({mcpTraces.length})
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
              title="Platform Guide"
            >
              <HelpCircle className="w-4 h-4" />
            </button>
            <span className="hidden md:inline text-[12px] text-[#64748B] pl-1 border-l border-[#E2E8F0]">
              Workspace Operator
            </span>
          </div>
        </header>

        <main className="flex-1 min-w-0 flex flex-col">{children}</main>
      </div>

      {/* Interactive MCP Tools & Live Groq/Grok AI Copilot Drawer */}
      <McpAssistantDrawer open={aiDrawerOpen} onClose={() => setAiDrawerOpen(false)} />

      {/* Help Drawer */}
      <Drawer
        open={helpOpen}
        onClose={() => setHelpOpen(false)}
        title="ProvAI AutoML Studio Guide"
        subtitle="9-Step CSV-First Enterprise AutoML Workflow"
      >
        <div className="space-y-3 text-[12.5px] text-slate-700">
          <p>
            Follow the 9-step experiment wizard powered by live FastAPI, MLflow, Optuna, and Groq LLM services:
          </p>
          <ol className="space-y-1.5 pl-4 list-decimal">
            <li><strong>Details:</strong> Name your experiment, project, ML category, and tags.</li>
            <li><strong>Source:</strong> Upload a CSV file directly into the database (or pick an existing uploaded table).</li>
            <li><strong>Validation:</strong> Inspect real quality checks, distributions, correlations, half-split PSI data drift, and column flags.</li>
            <li><strong>Features:</strong> Assign target (Y), input features (X), or Skip after validating your data.</li>
            <li><strong>Preprocessing:</strong> Configure numeric/categorical imputation, encoding, scaling, outlier handling, and feature engineering options with dropdown selectors.</li>
            <li><strong>Training:</strong> Select algorithms, split/CV ratios, regularization, Optuna trials, and run live training.</li>
            <li><strong>Evaluation:</strong> Inspect leaderboard, Model Health, Bias–Variance, Explainability, Improvement Plan, and Champion selection.</li>
            <li><strong>Governance:</strong> Register & promote versions in the live MLflow Model Registry.</li>
            <li><strong>Review:</strong> Review final configuration, holdout evaluation, and launch deployment/monitoring.</li>
          </ol>
          <div className="flex items-center gap-2 text-emerald-700 text-[12px] font-medium pt-2">
            <CheckCircle2 className="w-4 h-4" /> Zero fake metrics or silent mock fallbacks.
          </div>
        </div>
      </Drawer>
    </div>
  );
}
