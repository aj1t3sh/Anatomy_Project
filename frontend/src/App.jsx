import React from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AuthProvider, useAuth } from "./context/AuthContext";
import { ToastProvider } from "./context/ToastContext";
import DashboardLayout from "./layouts/DashboardLayout";
import AudioVivaPage from "./pages/AudioVivaPage";
import DashboardPage from "./pages/DashboardPage";
import DecoderPage from "./pages/DecoderPage";
import DiagramEvalPage from "./pages/DiagramEvalPage";
import EncoderPage from "./pages/EncoderPage";
import KnowledgeBasePage from "./pages/KnowledgeBasePage";
import LoginPage from "./pages/LoginPage";
import Module1TextPage from "./pages/Module1TextPage";
import ProfilePage from "./pages/ProfilePage";
import RagQueryPage from "./pages/RagQueryPage";
import RegisterPage from "./pages/RegisterPage";
import Seq2SeqPage from "./pages/Seq2SeqPage";
import TransformerEvalPage from "./pages/TransformerEvalPage";
import TransformerLabPage from "./pages/TransformerLabPage";
import VideoAnalyzerPage from "./pages/VideoAnalyzerPage";
import VivaHistoryPage from "./pages/VivaHistoryPage";

function ProtectedRoute({ children }) {
  const { user, loading } = useAuth();
  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-[#F4F7FA] text-navy-800 text-sm font-medium">
        Initializing session...
      </div>
    );
  }
  return user ? children : <Navigate to="/login" replace />;
}

export default function App() {
  return (
    <AuthProvider>
      <ToastProvider>
        <BrowserRouter>
          <Routes>
            <Route path="/login" element={<LoginPage />} />
            <Route path="/register" element={<RegisterPage />} />

            <Route
              path="/"
              element={
                <ProtectedRoute>
                  <DashboardLayout />
                </ProtectedRoute>
              }
            >
              <Route index element={<Navigate to="/dashboard" replace />} />
              <Route path="dashboard" element={<DashboardPage />} />
              <Route path="history" element={<VivaHistoryPage />} />
              <Route path="profile" element={<ProfilePage />} />

              <Route path="module1" element={<Module1TextPage />} />
              <Route path="module1/audio" element={<AudioVivaPage />} />
              <Route path="module1/video" element={<VideoAnalyzerPage />} />
              <Route path="module1/image" element={<DiagramEvalPage />} />

              <Route path="module2" element={<TransformerLabPage />} />
              <Route path="module2/encoder" element={<EncoderPage />} />
              <Route path="module2/decoder" element={<DecoderPage />} />
              <Route path="module2/encoder-decoder" element={<Seq2SeqPage />} />
              <Route path="module2/evaluation" element={<TransformerEvalPage />} />

              <Route path="module3" element={<RagQueryPage />} />
              <Route path="module3/knowledge-base" element={<KnowledgeBasePage />} />
            </Route>

            <Route path="*" element={<Navigate to="/dashboard" replace />} />
          </Routes>
        </BrowserRouter>
      </ToastProvider>
    </AuthProvider>
  );
}
