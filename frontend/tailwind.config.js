/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'Segoe UI', 'Roboto', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'monospace'],
      },
      colors: {
        prov: {
          bg: '#F8FAFC',
          surface: '#FFFFFF',
          sidebar: '#0F172A',
          'sidebar-hover': '#1E293B',
          accent: '#2563EB',
          'accent-hover': '#1D4ED8',
          'accent-soft': '#EFF6FF',
          text: '#0F172A',
          muted: '#64748B',
          border: '#E2E8F0',
          success: '#16A34A',
          warning: '#D97706',
          error: '#DC2626',
        },
      },
      borderRadius: {
        card: '10px',
        control: '7px',
      },
      boxShadow: {
        subtle: '0 1px 2px 0 rgba(15, 23, 42, 0.04)',
        card: '0 1px 3px 0 rgba(15, 23, 42, 0.05), 0 1px 2px -1px rgba(15, 23, 42, 0.04)',
        drawer: '-4px 0 24px rgba(15, 23, 42, 0.12)',
      },
    },
  },
  plugins: [],
};
