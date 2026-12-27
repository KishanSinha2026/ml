import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { AppLayout } from './layouts/AppLayout';
import { AutoMLWorkspacePage } from './pages/AutoMLWorkspacePage';
import {
  ComputePage,
  CreateExperimentPage,
  DataAssetsPage,
  ExploreIndustriesPage,
  GenericModelsPage,
  OverviewPage,
  ProjectsPage,
  SettingsPage,
  TrainingJobsPage,
} from './pages/ConsolePages';
import { ExperimentComparisonView } from './features/experiments/ExperimentComparisonView';
import { ModelRegistryView } from './features/registry/ModelRegistryView';
import { DeploymentsView } from './features/deployments/DeploymentsView';
import { MonitoringView } from './features/monitoring/MonitoringView';

const queryClient = new QueryClient();

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <AppLayout>
          <Routes>
            <Route path="/" element={<OverviewPage />} />
            <Route path="/create" element={<CreateExperimentPage />} />
            <Route path="/industries" element={<ExploreIndustriesPage />} />
            <Route path="/generic-models" element={<GenericModelsPage />} />
            <Route path="/workspace" element={<AutoMLWorkspacePage />} />
            <Route path="/projects" element={<ProjectsPage />} />
            <Route path="/data-assets" element={<DataAssetsPage />} />
            <Route path="/experiments" element={<ExperimentComparisonView />} />
            <Route path="/training-jobs" element={<TrainingJobsPage />} />
            <Route path="/registry" element={<ModelRegistryView />} />
            <Route path="/deployments" element={<DeploymentsView />} />
            <Route path="/monitoring" element={<MonitoringView />} />
            <Route path="/compute" element={<ComputePage />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </AppLayout>
      </BrowserRouter>
    </QueryClientProvider>
  );
}
