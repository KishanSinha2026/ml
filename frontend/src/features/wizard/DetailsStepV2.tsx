import React, { useState } from 'react';
import { HelpCircle, X } from 'lucide-react';
import { useAutoMLStore } from '../../stores/useAutoMLStore';

export function DetailsStepV2() {
  const {
    modelName,
    modelDescription,
    projectName,
    owner,
    tags,
    setModelMeta,
    setProjectName,
  } = useAutoMLStore();

  const [tagInput, setTagInput] = useState('');

  const handleTagKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter' && tagInput.trim()) {
      e.preventDefault();
      const next = tagInput.trim().toLowerCase();
      if (!tags.includes(next)) {
        setModelMeta({ tags: [...tags, next] });
      }
      setTagInput('');
    }
  };

  return (
    <div className="bg-white border border-[#E2E8F0] rounded-[12px] p-6 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-[16px] font-semibold text-[#0F172A]">Step 1 · Experiment details</h2>
        <span className="text-[12px] text-[#64748B]">
          Supervised / Unsupervised &amp; ML category are chosen once in Step 4 (Features), after uploading and validating your CSV.
        </span>
      </div>

      <div className="space-y-4">
        <div>
          <label className="block text-[12.5px] font-semibold text-[#0F172A] mb-1.5">
            Experiment name
          </label>
          <input
            type="text"
            value={modelName}
            onChange={(e) => setModelMeta({ modelName: e.target.value })}
            placeholder="e.g. Sales Forecast - V1"
            className="w-full px-3.5 py-2.5 bg-white border border-[#E2E8F0] rounded-[8px] text-[13.5px] text-[#0F172A] focus:outline-none focus:border-[#2563EB] focus:ring-2 focus:ring-blue-500/10"
          />
        </div>

        <div>
          <label className="block text-[12.5px] font-semibold text-[#0F172A] mb-1.5">
            Description
          </label>
          <textarea
            rows={3}
            value={modelDescription}
            onChange={(e) => setModelMeta({ modelDescription: e.target.value })}
            placeholder="Describe what this experiment predicts and its business objective."
            className="w-full px-3.5 py-2.5 bg-white border border-[#E2E8F0] rounded-[8px] text-[13.5px] text-[#0F172A] focus:outline-none focus:border-[#2563EB] focus:ring-2 focus:ring-blue-500/10 resize-y"
          />
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <label className="block text-[12.5px] font-semibold text-[#0F172A] mb-1.5">
              Project
            </label>
            <input
              type="text"
              value={projectName}
              onChange={(e) => setProjectName(e.target.value)}
              className="w-full px-3.5 py-2 bg-white border border-[#E2E8F0] rounded-[8px] text-[13px] text-[#0F172A] focus:outline-none focus:border-[#2563EB]"
            />
          </div>

          <div>
            <label className="flex items-center gap-1.5 text-[12.5px] font-semibold text-[#0F172A] mb-1.5">
              Owner
              <HelpCircle className="w-3.5 h-3.5 text-slate-400" />
            </label>
            <input
              type="text"
              value={owner}
              onChange={(e) => setModelMeta({ owner: e.target.value })}
              className="w-full px-3.5 py-2 bg-white border border-[#E2E8F0] rounded-[8px] text-[13px] text-[#0F172A] focus:outline-none focus:border-[#2563EB]"
            />
          </div>
        </div>

        <div>
          <label className="block text-[12.5px] font-semibold text-[#0F172A] mb-1.5">
            Tags
          </label>
          <input
            type="text"
            value={tagInput}
            onChange={(e) => setTagInput(e.target.value)}
            onKeyDown={handleTagKeyDown}
            placeholder="Add a tag and press Enter"
            className="w-full px-3.5 py-2 bg-white border border-[#E2E8F0] rounded-[8px] text-[13px] text-[#0F172A] focus:outline-none focus:border-[#2563EB]"
          />
          {tags.length > 0 && (
            <div className="flex flex-wrap gap-1.5 mt-2">
              {tags.map((t) => (
                <span
                  key={t}
                  className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full bg-blue-50 text-[#2563EB] border border-blue-200 text-[11.5px] font-medium"
                >
                  {t}
                  <button
                    type="button"
                    onClick={() => setModelMeta({ tags: tags.filter((x) => x !== t) })}
                    className="hover:text-blue-900"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </span>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
