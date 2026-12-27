import { useState } from 'react';
import { Sparkles, Check, X, SlidersHorizontal, ChevronDown, ChevronUp, Cpu, AlertTriangle } from 'lucide-react';
import { Badge, Button, Card } from './ui/primitives';
import type { AIRecommendation } from '../types/automl';
import { cn } from '../utils/cn';

export function RecommendationCard({
  rec,
  onAction,
  compact = false,
}: {
  rec: AIRecommendation;
  onAction: (id: string, action: 'accepted' | 'modified' | 'ignored') => void;
  compact?: boolean;
}) {
  const [expanded, setExpanded] = useState(!compact);
  const sevTone = rec.severity === 'High' ? 'red' : rec.severity === 'Medium' ? 'amber' : 'blue';

  return (
    <Card
      className={cn(
        'p-3 transition-colors',
        rec.status === 'accepted' && 'border-emerald-200 bg-emerald-50/30',
        rec.status === 'ignored' && 'opacity-60 bg-slate-50'
      )}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex items-center gap-1.5 flex-wrap mb-1">
            <Badge tone={sevTone}>{rec.severity}</Badge>
            <Badge tone="slate">{rec.category}</Badge>
            {rec.status !== 'pending' && (
              <Badge tone={rec.status === 'accepted' ? 'green' : rec.status === 'modified' ? 'blue' : 'neutral'}>
                {rec.status === 'accepted' ? 'Applied' : rec.status === 'modified' ? 'Modified' : 'Ignored'}
              </Badge>
            )}
          </div>
          <h4 className="text-[12.5px] font-semibold text-[#0F172A] leading-snug">{rec.title}</h4>
        </div>
        <button
          type="button"
          onClick={() => setExpanded((e) => !e)}
          className="p-1 text-slate-400 hover:text-slate-700 rounded"
          title="Toggle details"
        >
          {expanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </button>
      </div>

      {expanded && (
        <div className="mt-2.5 space-y-2 text-[11.5px]">
          <div>
            <span className="font-semibold text-slate-700">Issue: </span>
            <span className="text-slate-600">{rec.detectedIssue}</span>
          </div>
          <div className="bg-slate-50 border border-slate-200/80 rounded-[6px] px-2.5 py-1.5 text-slate-700">
            <span className="font-semibold">Evidence: </span>
            {rec.evidence}
          </div>
          <div>
            <span className="font-semibold text-emerald-700">Expected benefit: </span>
            <span className="text-slate-600">{rec.expectedBenefit}</span>
          </div>
          <div>
            <span className="font-semibold text-amber-800">Trade-off / limitation: </span>
            <span className="text-slate-600">{rec.tradeOff}</span>
          </div>
          {rec.configDiff && rec.configDiff.length > 0 && (
            <div className="rounded-[6px] border border-slate-200 overflow-hidden">
              <div className="bg-slate-50 px-2 py-1 text-[10.5px] font-semibold text-slate-600 border-b border-slate-200">
                Proposed config diff · {rec.affectedConfig}
              </div>
              {rec.configDiff.map((d, i) => (
                <div key={i} className="grid grid-cols-3 text-[10.5px] font-mono px-2 py-1 border-b last:border-b-0 border-slate-100">
                  <span className="text-slate-700 font-medium truncate">{d.key}</span>
                  <span className="text-red-600 line-through truncate">{d.before}</span>
                  <span className="text-emerald-700 font-semibold truncate">{d.after}</span>
                </div>
              ))}
            </div>
          )}
          <div className="flex items-center justify-between text-[10.5px] text-slate-500 pt-0.5">
            <span className="inline-flex items-center gap-1 font-mono">
              <Cpu className="w-3 h-3 text-blue-500" />
              ProvAI Suggestion: {rec.mcpTool}
            </span>
            {rec.estimatedCost && <span>Cost: {rec.estimatedCost}</span>}
          </div>
        </div>
      )}

      {rec.status === 'pending' ? (
        <div className="flex items-center gap-1.5 mt-3 pt-2 border-t border-slate-100">
          <Button variant="primary" size="xs" onClick={() => onAction(rec.id, 'accepted')} className="flex-1">
            <Check className="w-3 h-3" /> Accept & Apply
          </Button>
          <Button variant="secondary" size="xs" onClick={() => onAction(rec.id, 'modified')}>
            <SlidersHorizontal className="w-3 h-3" /> Modify
          </Button>
          <Button variant="ghost" size="xs" onClick={() => onAction(rec.id, 'ignored')}>
            <X className="w-3 h-3" /> Reject
          </Button>
        </div>
      ) : (
        <div className="flex items-center justify-end mt-2 pt-2 border-t border-slate-100">
          <Button variant="ghost" size="xs" onClick={() => onAction(rec.id, 'modified')}>
            Reopen
          </Button>
        </div>
      )}
    </Card>
  );
}

export function PersistentRecommendationPanel({
  title = 'AI Recommendations',
  recommendations,
  onAction,
  mcpNote,
}: {
  title?: string;
  recommendations: AIRecommendation[];
  onAction: (id: string, action: 'accepted' | 'modified' | 'ignored') => void;
  mcpNote?: string;
}) {
  const pendingCount = recommendations.filter((r) => r.status === 'pending').length;

  return (
    <div className="space-y-2.5">
      <div className="bg-white border border-[#E2E8F0] rounded-[10px] overflow-hidden border-t-[3px] border-t-[#2563EB] shadow-subtle">
        <div className="px-3 py-2.5 flex items-center justify-between border-b border-slate-100">
          <div className="flex items-center gap-1.5">
            <Sparkles className="w-4 h-4 text-[#2563EB]" />
            <span className="text-[12.5px] font-semibold text-[#0F172A]">{title}</span>
          </div>
          <Badge tone={pendingCount > 0 ? 'blue' : 'green'}>
            {pendingCount} pending
          </Badge>
        </div>
        <div className="px-3 py-2 bg-slate-50/80 text-[11px] text-[#64748B] border-b border-slate-100 flex items-start gap-1.5">
          <AlertTriangle className="w-3.5 h-3.5 text-amber-600 shrink-0 mt-0.5" />
          <span>
            {mcpNote ||
              'Suggestions come from deterministic checks + ProvAI Suggestion engine. Every recommendation requires human review.'}
          </span>
        </div>
      </div>

      <div className="space-y-2">
        {recommendations.map((rec) => (
          <RecommendationCard key={rec.id} rec={rec} onAction={onAction} compact={recommendations.length > 3} />
        ))}
      </div>
    </div>
  );
}
