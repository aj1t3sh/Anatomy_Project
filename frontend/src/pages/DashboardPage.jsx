import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  Award,
  BookOpen,
  BrainCircuit,
  CheckCircle2,
  Database,
  Image as ImageIcon,
  Loader2,
  Mic,
  Server,
  Trash2,
  Users,
  XCircle,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import StatCard from "../components/StatCard";
import { useAuth } from "../context/AuthContext";
import { useToast } from "../context/ToastContext";
import api, { extractErrorMessage } from "../services/api";

export default function DashboardPage() {
  const { user } = useAuth();
  const { showToast } = useToast();
  const [stats, setStats] = useState(null);
  const [health, setHealth] = useState(null);
  const [users, setUsers] = useState([]);
  const [loading, setLoading] = useState(true);

  const loadData = async () => {
    setLoading(true);
    try {
      const [statsRes, healthRes] = await Promise.all([
        api.get("/dashboard/stats"),
        api.get("/health").catch(() => ({ data: null })),
      ]);
      setStats(statsRes.data);
      setHealth(healthRes.data);

      if (user?.role === "admin") {
        const usersRes = await api.get("/admin/users");
        setUsers(usersRes.data.items || []);
      }
    } catch (err) {
      showToast(extractErrorMessage(err, "Failed to load dashboard data."), "error");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, [user?.role]);

  const handleRoleChange = async (userId, role) => {
    try {
      await api.patch(`/admin/users/${userId}/role`, { role });
      showToast("User role updated.", "success");
      loadData();
    } catch (err) {
      showToast(extractErrorMessage(err), "error");
    }
  };

  const handleDeleteUser = async (userId) => {
    try {
      await api.delete(`/admin/users/${userId}`);
      showToast("User deleted.", "success");
      loadData();
    } catch (err) {
      showToast(extractErrorMessage(err), "error");
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center py-24 text-slate-500 gap-2">
        <Loader2 className="w-5 h-5 animate-spin text-teal-600" /> Loading live dashboard...
      </div>
    );
  }

  const summary = stats?.summary || {};
  const trend = stats?.score_trend || [];

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
        <div>
          <h1 className="text-2xl font-bold text-navy-800 capitalize">
            {user?.role} Dashboard
          </h1>
          <p className="text-sm text-slate-500">
            Welcome back, {user?.full_name}. Showing real-time MongoDB & microservice data.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Link to="/module1/audio" className="btn-primary text-xs py-2">
            <Mic className="w-3.5 h-3.5" /> Start Audio Viva
          </Link>
          <Link to="/module3" className="btn-navy text-xs py-2">
            <BookOpen className="w-3.5 h-3.5" /> Ask Textbook RAG
          </Link>
        </div>
      </div>

      {/* STUDENT DASHBOARD */}
      {user?.role === "student" && (
        <>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <StatCard title="Total Viva Sessions" value={summary.total_sessions ?? 0} icon={Activity} accent="navy" />
            <StatCard title="Average Score" value={`${summary.average_score ?? 0}%`} icon={Award} accent="teal" />
            <StatCard title="Audio Assessments" value={summary.audio_assessments ?? 0} icon={Mic} accent="emerald" />
            <StatCard title="Diagrams Evaluated" value={summary.diagram_evaluations ?? 0} icon={ImageIcon} accent="amber" />
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <div className="card p-5 lg:col-span-2">
              <h2 className="text-base font-bold text-navy-800 mb-4">Score Performance Trend</h2>
              {trend.length === 0 ? (
                <p className="text-sm text-slate-500 py-12 text-center">
                  No scored assessments yet. Complete an Audio Viva or Diagram Evaluation to see your chart.
                </p>
              ) : (
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={trend}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                      <XAxis dataKey="date" tick={{ fontSize: 12 }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 12 }} />
                      <Tooltip />
                      <Bar dataKey="score" fill="#0D9488" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>

            <div className="card p-5">
              <h2 className="text-base font-bold text-navy-800 mb-4">Weak Anatomy Topics</h2>
              {(stats?.weak_topics || []).length === 0 ? (
                <p className="text-sm text-slate-500 py-8 text-center">No recurring gaps recorded yet.</p>
              ) : (
                <ul className="space-y-2.5">
                  {stats.weak_topics.map((wt, i) => (
                    <li key={i} className="flex items-center justify-between text-sm bg-rose-50 border border-rose-100 rounded-lg px-3 py-2">
                      <span className="text-navy-800 truncate pr-2">{wt.topic}</span>
                      <span className="text-xs font-bold text-rose-700 shrink-0">{wt.count}x</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <Link to="/module1" className="card p-5 hover:border-teal-500 transition-colors">
              <Mic className="w-6 h-6 text-teal-600 mb-2" />
              <h3 className="font-bold text-navy-800">Module 1 · Multimodal</h3>
              <p className="text-xs text-slate-500 mt-1">Text Q&A, audio viva, lecture video, and diagram checks.</p>
            </Link>
            <Link to="/module2" className="card p-5 hover:border-teal-500 transition-colors">
              <BrainCircuit className="w-6 h-6 text-navy-700 mb-2" />
              <h3 className="font-bold text-navy-800">Module 2 · Transformers</h3>
              <p className="text-xs text-slate-500 mt-1">Test custom PyTorch encoder, decoder, and seq2seq models.</p>
            </Link>
            <Link to="/module3" className="card p-5 hover:border-teal-500 transition-colors">
              <BookOpen className="w-6 h-6 text-emerald-600 mb-2" />
              <h3 className="font-bold text-navy-800">Module 3 · Textbook RAG</h3>
              <p className="text-xs text-slate-500 mt-1">Source-grounded anatomy Q&A with ChromaDB citations.</p>
            </Link>
          </div>
        </>
      )}

      {/* PROFESSOR DASHBOARD */}
      {user?.role === "professor" && (
        <>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <StatCard title="Total Students" value={summary.total_students ?? 0} icon={Users} accent="navy" />
            <StatCard title="Total Sessions" value={summary.total_sessions ?? 0} icon={Activity} accent="teal" />
            <StatCard title="Cohort Avg Score" value={`${summary.average_score ?? 0}%`} icon={Award} accent="emerald" />
            <StatCard title="Diagrams Submitted" value={summary.diagram_evaluations ?? 0} icon={ImageIcon} accent="amber" />
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="card p-5">
              <h2 className="text-base font-bold text-navy-800 mb-4">Student-Wise Performance</h2>
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="text-left text-xs uppercase text-slate-500 border-b">
                      <th className="pb-2">Student</th>
                      <th className="pb-2">Sessions</th>
                      <th className="pb-2">Avg Score</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y">
                    {(stats?.student_performance || []).length === 0 ? (
                      <tr><td colSpan={3} className="py-6 text-center text-slate-500">No students registered yet.</td></tr>
                    ) : (
                      stats.student_performance.map((row) => (
                        <tr key={row.user_id}>
                          <td className="py-2.5">
                            <p className="font-medium text-navy-800">{row.full_name}</p>
                            <p className="text-xs text-slate-500">{row.email}</p>
                          </td>
                          <td className="py-2.5">{row.total_sessions}</td>
                          <td className="py-2.5 font-semibold text-teal-700">{row.average_score}%</td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="card p-5">
              <h2 className="text-base font-bold text-navy-800 mb-4">Common Missing Concepts</h2>
              {(stats?.weak_topics || []).length === 0 ? (
                <p className="text-sm text-slate-500 py-8 text-center">No missing concept data yet.</p>
              ) : (
                <ul className="space-y-2">
                  {stats.weak_topics.map((wt, i) => (
                    <li key={i} className="flex justify-between text-sm bg-slate-50 px-3 py-2 rounded-lg border">
                      <span>{wt.topic}</span>
                      <span className="font-bold text-navy-800">{wt.count}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        </>
      )}

      {/* ADMIN DASHBOARD */}
      {user?.role === "admin" && (
        <>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <StatCard title="Total Users" value={summary.total_users ?? 0} subtitle={`${summary.students ?? 0} stu · ${summary.professors ?? 0} prof`} icon={Users} accent="navy" />
            <StatCard title="Total Sessions" value={summary.total_sessions ?? 0} icon={Activity} accent="teal" />
            <StatCard title="Knowledge Docs" value={summary.knowledge_documents ?? 0} icon={Database} accent="emerald" />
            <StatCard title="Gateway Status" value={health?.status || "unknown"} icon={Server} accent="amber" />
          </div>

          <div className="card p-5">
            <h2 className="text-base font-bold text-navy-800 mb-3">Microservice Health</h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              {Object.entries(health?.details?.services || {}).map(([name, info]) => (
                <div key={name} className="p-3 rounded-lg border bg-slate-50 flex items-center justify-between">
                  <div>
                    <p className="text-xs font-bold text-navy-800">{name}</p>
                    <p className="text-[11px] text-slate-500 capitalize">{info.status}</p>
                  </div>
                  {info.status === "healthy" ? (
                    <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                  ) : (
                    <XCircle className="w-4 h-4 text-rose-500" />
                  )}
                </div>
              ))}
            </div>
          </div>

          <div className="card p-5">
            <h2 className="text-base font-bold text-navy-800 mb-4">User & Role Management</h2>
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-left text-xs uppercase text-slate-500 border-b">
                    <th className="pb-2">User</th>
                    <th className="pb-2">Department</th>
                    <th className="pb-2">Role</th>
                    <th className="pb-2 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {users.map((u) => (
                    <tr key={u.user_id}>
                      <td className="py-2.5">
                        <p className="font-medium text-navy-800">{u.full_name}</p>
                        <p className="text-xs text-slate-500">{u.email}</p>
                      </td>
                      <td className="py-2.5 text-slate-600">{u.department}</td>
                      <td className="py-2.5">
                        <select
                          value={u.role}
                          onChange={(e) => handleRoleChange(u.user_id, e.target.value)}
                          className="rounded-lg border border-slate-300 px-2.5 py-1 text-xs"
                        >
                          <option value="student">student</option>
                          <option value="professor">professor</option>
                          <option value="admin">admin</option>
                        </select>
                      </td>
                      <td className="py-2.5 text-right">
                        {u.user_id !== user.user_id && (
                          <button
                            onClick={() => handleDeleteUser(u.user_id)}
                            className="p-1.5 text-rose-600 hover:bg-rose-50 rounded-lg"
                            title="Delete user"
                          >
                            <Trash2 className="w-4 h-4" />
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
