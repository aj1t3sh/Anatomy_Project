import React, { useEffect, useState } from "react";
import { History, Loader2 } from "lucide-react";
import api, { extractErrorMessage } from "../services/api";
import { useToast } from "../context/ToastContext";

export default function VivaHistoryPage() {
  const { showToast } = useToast();
  const [items, setItems] = useState([]);
  const [total, setTotal] = useState(0);
  const [modality, setModality] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const fetchHistory = async () => {
      setLoading(true);
      try {
        const params = modality ? { modality } : {};
        const { data } = await api.get("/viva/history", { params });
        setItems(data.items || []);
        setTotal(data.total || 0);
      } catch (err) {
        showToast(extractErrorMessage(err), "error");
      } finally {
        setLoading(false);
      }
    };
    fetchHistory();
  }, [modality]);

  return (
    <div className="space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-navy-800 flex items-center gap-2">
            <History className="w-6 h-6 text-teal-600" /> Viva Assessment History
          </h1>
          <p className="text-sm text-slate-500">{total} recorded session(s) stored in MongoDB.</p>
        </div>
        <select
          value={modality}
          onChange={(e) => setModality(e.target.value)}
          className="input-field sm:w-48"
        >
          <option value="">All Modalities</option>
          <option value="text">Text Q&A</option>
          <option value="audio">Audio Viva</option>
          <option value="video">Video Analysis</option>
          <option value="image">Diagram Check</option>
          <option value="rag">Textbook RAG</option>
        </select>
      </div>

      <div className="card overflow-hidden">
        {loading ? (
          <div className="py-16 flex justify-center items-center gap-2 text-slate-500">
            <Loader2 className="w-5 h-5 animate-spin text-teal-600" /> Loading history...
          </div>
        ) : items.length === 0 ? (
          <p className="py-14 text-center text-sm text-slate-500">
            No viva sessions found for the selected filter.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="bg-slate-50 border-b text-xs uppercase text-slate-500">
                <tr>
                  <th className="text-left px-4 py-3">Date</th>
                  <th className="text-left px-4 py-3">Modality</th>
                  <th className="text-left px-4 py-3">Prompt / Topic</th>
                  <th className="text-left px-4 py-3">Student</th>
                  <th className="text-right px-4 py-3">Score</th>
                </tr>
              </thead>
              <tbody className="divide-y">
                {items.map((item) => (
                  <tr key={item.session_id} className="hover:bg-slate-50">
                    <td className="px-4 py-3 text-xs text-slate-500 whitespace-nowrap">
                      {item.created_at ? new Date(item.created_at).toLocaleString() : "—"}
                    </td>
                    <td className="px-4 py-3">
                      <span className="px-2 py-0.5 rounded-full text-xs font-semibold capitalize bg-navy-50 text-navy-800">
                        {item.modality}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-navy-800 max-w-md truncate">{item.prompt}</td>
                    <td className="px-4 py-3 text-slate-600">{item.user_name || item.user_id}</td>
                    <td className="px-4 py-3 text-right font-semibold text-teal-700">
                      {item.score !== null && item.score !== undefined ? `${item.score}%` : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
