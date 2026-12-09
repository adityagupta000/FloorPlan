FROM node:24-bookworm-slim AS build
WORKDIR /app
ENV NEXT_TELEMETRY_DISABLED=1 API_INTERNAL_URL=http://api:5000
COPY frontend/package*.json ./
RUN npm ci
COPY frontend ./
RUN npm run typecheck && npm run build && npm prune --omit=dev
FROM node:24-bookworm-slim
WORKDIR /app
ENV NODE_ENV=production NEXT_TELEMETRY_DISABLED=1 API_INTERNAL_URL=http://api:5000
COPY --from=build --chown=node:node /app /app
USER node
CMD ["npm","start"]
