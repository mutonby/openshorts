import path from "node:path";
import { Config } from "@remotion/cli/config";

const root = process.cwd();
Config.setPublicDir(path.resolve(root, "../dashboard/public"));
Config.overrideWebpackConfig((config) => ({
  ...config,
  resolve: {
    ...config.resolve,
    modules: [...(config.resolve?.modules ?? ["node_modules"]), path.join(root, "node_modules")],
  },
}));
