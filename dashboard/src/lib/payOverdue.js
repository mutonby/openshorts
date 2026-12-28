import { useCallback, useEffect, useRef, useState } from 'react';
import { useAuth } from '../contexts/AuthContext';
import { apiJson } from './api';

// Opens the page where a failed renewal is paid (Stripe's own, for that
// invoice). It has no way back to the app, so it goes in a new tab and this one
// reads the account again when the customer returns to it.
export function usePayOverdue() {
  const { refreshMe } = useAuth();
  const [paying, setPaying] = useState(false);
  const busyRef = useRef(false);
  const [opened, setOpened] = useState(false);

  useEffect(() => {
    if (!opened) return undefined;
    let timer;
    const onFocus = () => {
      refreshMe();
      // The plan comes back with Stripe's webhook, a moment after the payment.
      clearTimeout(timer);
      timer = setTimeout(refreshMe, 5000);
    };
    window.addEventListener('focus', onFocus);
    return () => { window.removeEventListener('focus', onFocus); clearTimeout(timer); };
  }, [opened, refreshMe]);

  const pay = useCallback(async () => {
    if (busyRef.current) return;
    busyRef.current = true;
    setPaying(true);
    // Opened inside the click: after the request a browser takes it for a popup.
    const tab = window.open('', '_blank');
    try {
      const { url } = await apiJson('/api/billing/pay-invoice', { method: 'POST' });
      if (tab) {
        tab.opener = null;
        tab.location.href = url;
        setOpened(true);
      } else {
        window.location.href = url;
      }
    } catch (_) {
      tab?.close();
      alert('Could not open the payment page. Try again.');
    }
    busyRef.current = false;
    setPaying(false);
  }, []);

  return { pay, paying };
}
