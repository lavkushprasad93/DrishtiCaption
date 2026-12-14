FROM node:22-bookworm-slim AS build

WORKDIR /app

COPY package.json package-lock.json ./
COPY client/package.json ./client/package.json
RUN npm ci --workspace @drishticaption/client --include-workspace-root=false

COPY client ./client
COPY vite.config.js ./
RUN npm run build --workspace @drishticaption/client

FROM node:22-bookworm-slim

ENV NODE_ENV=production

WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci --omit=dev --workspaces=false

COPY --chown=node:node server.js captioner.js ./
COPY --chown=node:node models/resnet50_features.onnx models/encoder.onnx models/decoder_step.onnx models/vocab.json ./models/
COPY --chown=node:node static/samples ./static/samples
COPY --from=build --chown=node:node /app/client/dist ./client/dist

USER node

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD node -e "fetch('http://127.0.0.1:8000/api/health').then((response) => { if (!response.ok) process.exit(1); }).catch(() => process.exit(1))"

CMD ["node", "server.js"]
