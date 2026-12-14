import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AgriSite AI — Agricultural Site Problem Detection",
  description:
    "Introduction to AI project combining computer-vision crop inspection and environmental sensor ML models to diagnose agricultural site problems.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
