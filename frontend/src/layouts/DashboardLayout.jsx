import React, { useState } from "react";
import { NavLink, Outlet, useNavigate } from "react-router-dom";
import {
  Activity,
  BarChart3,
  BookOpen,
  BrainCircuit,
  Database,
  FileText,
  History,
  Image as ImageIcon,
  LayoutDashboard,
  LogOut,
  Menu,
  Mic,
  Settings,
  Sparkles,
  Stethoscope,
  Video,
  X,
} from "lucide-react";
import { useAuth } from "../context/AuthContext";

const navGroups = [
  {
    label: "Overview",
    items: [
      { to: "/dashboard", label: "Dashboard", icon: LayoutDashboard },
      { to: "/history", label: "Viva History", icon: History },
    ],
  },
  {
    label: "Module 1 · Multimodal AI",
    items: [
      { to: "/module1", label: "Text Q&A Examiner", icon: Stethoscope, end: true },
      { to: "/module1/audio", label: "Audio Viva Grader", icon: Mic },
      { to: "/module1/video", label: "Video Analyzer", icon: Video },
      { to: "/module1/image", label: "Diagram Evaluator", icon: ImageIcon },
    ],
  },
  {
    label: "Module 2 · Transformers",
    items: [
      { to: "/module2", label: "Transformer Lab", icon: BrainCircuit, end: true },
      { to: "/module2/encoder", label: "Encoder Classifier", icon: Activity },
      { to: "/module2/decoder", label: "Decoder Generator", icon: Sparkles },
      { to: "/module2/encoder-decoder", label: "Seq2Seq Summarizer", icon: FileText },
      { to: "/module2/evaluation", label: "Metrics & Training", icon: BarChart3 },
    ],
  },
  {
    label: "Module 3 · Anatomy RAG",
    items: [
      { to: "/module3", label: "Textbook RAG Q&A", icon: BookOpen, end: true },
      { to: "/module3/knowledge-base", label: "Knowledge Base", icon: Database },
    ],
  },
];

export default function DashboardLayout() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const handleLogout = async () => {
    await logout();
    navigate("/login");
  };

  return (
    <div className="min-h-screen flex bg-[#F4F7FA]">
      {sidebarOpen && (
        <div
          className="fixed inset-0 bg-navy-900/50 z-30 lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      <aside
        className={`fixed lg:static inset-y-0 left-0 z-40 w-64 bg-navy-800 text-slate-100 flex flex-col transition-transform lg:translate-x-0 ${
          sidebarOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="px-5 py-5 border-b border-navy-600/70 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-teal-600 flex items-center justify-center font-bold text-white shadow">
              A+
            </div>
            <div>
              <h1 className="text-sm font-bold leading-tight text-white">Anatomy Viva AI</h1>
              <p className="text-[11px] text-teal-100/80">Examiner Platform</p>
            </div>
          </div>
          <button onClick={() => setSidebarOpen(false)} className="lg:hidden text-slate-300">
            <X className="w-5 h-5" />
          </button>
        </div>

        <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-5">
          {navGroups.map((group) => (
            <div key={group.label}>
              <p className="px-3 mb-1.5 text-[10px] font-semibold uppercase tracking-widest text-slate-400">
                {group.label}
              </p>
              <div className="space-y-0.5">
                {group.items.map((item) => {
                  const Icon = item.icon;
                  return (
                    <NavLink
                      key={item.to}
                      to={item.to}
                      end={item.end}
                      onClick={() => setSidebarOpen(false)}
                      className={({ isActive }) =>
                        `flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm font-medium transition-colors ${
                          isActive
                            ? "bg-teal-600 text-white shadow-sm"
                            : "text-slate-300 hover:bg-navy-700 hover:text-white"
                        }`
                      }
                    >
                      <Icon className="w-4 h-4 shrink-0" />
                      <span className="truncate">{item.label}</span>
                    </NavLink>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>

        <div className="p-3 border-t border-navy-600/70 space-y-1">
          <NavLink
            to="/profile"
            onClick={() => setSidebarOpen(false)}
            className={({ isActive }) =>
              `flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm font-medium transition-colors ${
                isActive ? "bg-navy-700 text-white" : "text-slate-300 hover:bg-navy-700"
              }`
            }
          >
            <Settings className="w-4 h-4" />
            Profile & Settings
          </NavLink>
          <button
            onClick={handleLogout}
            className="w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm font-medium text-rose-300 hover:bg-navy-700 hover:text-rose-200 transition-colors"
          >
            <LogOut className="w-4 h-4" />
            Sign Out
          </button>
        </div>
      </aside>

      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-16 bg-white border-b border-slate-200 px-4 lg:px-8 flex items-center justify-between sticky top-0 z-20">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setSidebarOpen(true)}
              className="lg:hidden p-2 rounded-lg hover:bg-slate-100"
            >
              <Menu className="w-5 h-5 text-navy-800" />
            </button>
            <span className="text-sm font-semibold text-navy-800">
              Anatomy – AI Viva Examiner
            </span>
          </div>
          <div className="flex items-center gap-3">
            <span className="px-2.5 py-1 rounded-full text-xs font-semibold capitalize bg-teal-50 text-teal-700 border border-teal-200">
              {user?.role || "student"}
            </span>
            <div className="hidden sm:block text-right">
              <p className="text-xs font-semibold text-navy-800 leading-tight">{user?.full_name}</p>
              <p className="text-[11px] text-slate-500 leading-tight">{user?.email}</p>
            </div>
          </div>
        </header>

        <main className="flex-1 p-4 lg:p-8 max-w-7xl w-full mx-auto">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
