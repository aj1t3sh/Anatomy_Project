import React, { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { Loader2, Lock, Mail, Stethoscope } from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { useToast } from "../context/ToastContext";
import { extractErrorMessage } from "../services/api";

export default function LoginPage() {
  const { login } = useAuth();
  const { showToast } = useToast();
  const navigate = useNavigate();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setSubmitting(true);
    try {
      await login(email, password);
      showToast("Signed in successfully.", "success");
      navigate("/dashboard");
    } catch (err) {
      showToast(extractErrorMessage(err, "Login failed."), "error");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="min-h-screen flex bg-[#F4F7FA]">
      <div className="hidden lg:flex lg:w-1/2 bg-navy-800 text-white p-12 flex-col justify-between">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-teal-600 flex items-center justify-center font-bold">
            A+
          </div>
          <span className="text-lg font-bold tracking-tight">Anatomy – AI Viva Examiner</span>
        </div>
        <div className="max-w-lg space-y-5">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-teal-600/20 border border-teal-500/40 text-teal-100 text-xs font-semibold">
            <Stethoscope className="w-3.5 h-3.5" /> Multimodal AI · Custom Transformers · Anatomy RAG
          </div>
          <h1 className="text-4xl font-bold leading-tight">
            Grade Spoken Answers and Check Labelled Diagrams Against Textbook Knowledge.
          </h1>
          <p className="text-slate-300 leading-relaxed">
            A unified academic platform combining Google Gemini multimodal examination, three custom
            from-scratch PyTorch Transformers, and persistent ChromaDB Retrieval-Augmented Generation.
          </p>
        </div>
        <p className="text-xs text-slate-400">
          Protected with Argon2id hashing, short-lived JWT access tokens, refresh rotation, and RBAC.
        </p>
      </div>

      <div className="flex-1 flex items-center justify-center p-6">
        <div className="card w-full max-w-md p-8">
          <h2 className="text-2xl font-bold text-navy-800">Sign In</h2>
          <p className="text-sm text-slate-500 mt-1">
            Access your Anatomy Viva Examiner dashboard.
          </p>

          <form onSubmit={handleSubmit} className="mt-6 space-y-4">
            <div>
              <label className="label-text">Email Address</label>
              <div className="relative">
                <Mail className="w-4 h-4 text-slate-400 absolute left-3 top-3" />
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  className="input-field pl-10"
                  placeholder="student@anatomyviva.edu"
                />
              </div>
            </div>
            <div>
              <label className="label-text">Password</label>
              <div className="relative">
                <Lock className="w-4 h-4 text-slate-400 absolute left-3 top-3" />
                <input
                  type="password"
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="input-field pl-10"
                  placeholder="Enter your password"
                />
              </div>
            </div>
            <button type="submit" disabled={submitting} className="btn-primary w-full mt-2">
              {submitting && <Loader2 className="w-4 h-4 animate-spin" />}
              Sign In
            </button>
          </form>

          <p className="mt-6 text-center text-sm text-slate-600">
            New to the platform?{" "}
            <Link to="/register" className="text-teal-700 font-semibold hover:underline">
              Create an account
            </Link>
          </p>
        </div>
      </div>
    </div>
  );
}
