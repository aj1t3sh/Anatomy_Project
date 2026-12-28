import React from "react";

export default function StatCard({ title, value, subtitle, icon: Icon, accent = "teal" }) {
  const accentMap = {
    teal: "bg-teal-50 text-teal-700 border-teal-100",
    navy: "bg-navy-50 text-navy-800 border-navy-100",
    amber: "bg-amber-50 text-amber-700 border-amber-100",
    emerald: "bg-emerald-50 text-emerald-700 border-emerald-100",
  };
  return (
    <div className="card p-5 flex items-start justify-between">
      <div>
        <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">{title}</p>
        <p className="mt-2 text-2xl font-bold text-navy-800">{value}</p>
        {subtitle && <p className="mt-1 text-xs text-slate-500">{subtitle}</p>}
      </div>
      {Icon && (
        <div className={`p-2.5 rounded-xl border ${accentMap[accent] || accentMap.teal}`}>
          <Icon className="w-5 h-5" />
        </div>
      )}
    </div>
  );
}
