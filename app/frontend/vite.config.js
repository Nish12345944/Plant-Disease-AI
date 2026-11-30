
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import basicSsl from "@vitejs/plugin-basic-ssl";

export default defineConfig({
  plugins: [
    react(),
    basicSsl(),
  ],

  server: {
    host: "0.0.0.0",
    port: 5174,
    https: true,

    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,

        configure: (proxy) => {
          proxy.on("error", (err, _req, res) => {
            if (!res.headersSent && res.writeHead) {
              res.writeHead(503, {
                "Content-Type": "application/json",
              });

              res.end(
                JSON.stringify({
                  status: "starting",
                  detail:
                    "Backend server is booting up or unreachable.",
                })
              );
            }
          });
        },
      },
    },
  },
});
