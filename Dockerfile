# Minimal local dev/test sandbox image for Node-RED
# Run `yarn build` first so dist/ contains compiled JS and kalman-temp.html.
FROM nodered/node-red:latest

WORKDIR /usr/src/node-red/node_modules/@bendenoz/node-red-kalman-temp

COPY --chown=node-red:root package.json yarn.lock ./
RUN yarn install --production --frozen-lockfile

COPY --chown=node-red:root dist/ ./dist/
COPY --chown=node-red:root examples/ ./examples/

WORKDIR /usr/src/node-red
