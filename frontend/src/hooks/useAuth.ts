import { useEffect, useState } from "react";
import { api, setStoredToken } from "../services/api";

export interface UserProfile {
  username: string;
  full_name: string;
  email?: string;
  role: string;
}

export function useAuth() {
  const [user, setUser] = useState<UserProfile>({
    username: "guest_researcher",
    full_name: "Academic Reviewer",
    role: "viewer",
  });
  const [authenticated, setAuthenticated] = useState(false);

  const refreshUser = async () => {
    try {
      const res = await api.me();
      setAuthenticated(Boolean(res.authenticated));
      if (res.user) setUser(res.user);
    } catch {
      setAuthenticated(false);
    }
  };

  useEffect(() => {
    refreshUser();
  }, []);

  const login = async (username: string, password: string) => {
    const res = await api.login(username, password);
    setStoredToken(res.access_token);
    setUser(res.user);
    setAuthenticated(true);
    return res.user;
  };

  const logout = () => {
    setStoredToken(null);
    setAuthenticated(false);
    setUser({ username: "guest_researcher", full_name: "Academic Reviewer", role: "viewer" });
  };

  return { user, authenticated, login, logout, refreshUser };
}
